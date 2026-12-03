/* ----------------------------------------------------------------
 * hnswrepack.c -- ATL P2 repack pipeline (stages 1-4)
 *
 * Build-time layout optimization: the index is first built plain
 * vanilla (CreateGraphPages + WriteNeighborTuples, spilling to disk
 * whenever maintenance_work_mem is exhausted), and the trace
 * collection then runs against the *materialized* index.  The
 * physical layout only needs tuple positions, never the graph
 * contents in memory.
 *
 * Stages implemented here:
 *
 *   Stage 1 -- Physical-order ID assignment
 *     (AtlAssignPhysicalIds): one sequential scan over all index
 *     pages assigns every ElementTuple and NeighborTuple a stable
 *     ID in (blkno, offno) order, and builds the forward
 *     (id -> location+length) and reverse (location -> id) maps.
 *     E/N tuples are distinguished by the tuple type byte -- the
 *     centralized SEN storage keeps them on two separate page
 *     chains, so every page is pure (see hnswbuild.c
 *     CreateGraphPages: the ElementTuple chain and the
 *     NeighborTuple chain are each linked through
 *     opaque->nextblkno; the two chains are NOT linked to each
 *     other, and their pages interleave physically because
 *     CreateGraphPages allocates the first E and first N page
 *     back-to-back and then appends to both chains as tuples
 *     stream in; metapage->insertPage / neighborInsertPage track
 *     the two chain tails).
 *
 *   Stage 2 -- Trace collection on the on-disk index
 *     (AtlRepackTraceQuery + AtlRepackSearchLayer): for each
 *     sampled query (query vector = the sampled tuple's own
 *     vector, read from its ElementTuple page), walk the index
 *     exactly like a real search:
 *       - layers > 0: greedy search with ef=1  (matches the
 *         vanilla query path, hnswscan.c GetScanItems)
 *       - layer 0: ef = hnsw.atl_ef_search
 *     Every NeighborTuple read (candidate expansion) and every
 *     ElementTuple read (distance computation) is recorded as an
 *     AtlTraceEntry with its physical ID and immediately folded
 *     into the shared bounded Space-Saving counters
 *     (AtlFoldTraceIntoCounters) with the same window/decay.
 *
 *   Stage 3 -- Affinity packing (dematerialized)
 *     Reuses the packing/refinement engines of hnswatl.c on the
 *     physical ID space via their *FromCounters entry points: every
 *     tuple row's top-K partners are extracted on demand from the
 *     shared bounded counters (identical selection semantics to the
 *     matrix build, tie-break included), so the N×K affinity matrix
 *     is never materialized in the repack route.  Page counts and
 *     per-stage timings are logged.  The packed write order (page-
 *     major sequence of physical IDs, one per chain) is kept for
 *     stage 4.
 *
 *   Stage 4 -- In-place two-pass rewrite (AtlRewritePackedLayout)
 *     Rewrites the index pages so the packed order becomes the
 *     physical layout, with every internal pointer remapped:
 *
 *       mapping: simulate the space-based page fill of pass 2 in
 *         packed order (the same PageGetFreeSpace gate as the page
 *         fill below) and build one old->new location hash.  The
 *         new layout convention: the E chain is contiguous from
 *         HNSW_HEAD_BLKNO, the N chain contiguous after it, chains
 *         linked internally via opaque->nextblkno and unlinked
 *         from each other (the old vanilla layout instead has
 *         the two chains' pages interleaved, so old chain starts
 *         are never assumed -- the per-ID location map from stage 1
 *         is authoritative for reads).
 *
 *       pass 1 (extract): walk both packed orders, read every
 *         tuple's raw bytes from its OLD location, remap
 *         etup->neighbortid (an old N location) and every valid
 *         ntup->indextids[] entry (old E locations) through the
 *         mapping, and append the rewritten bytes to one temporary
 *         BufFile per chain ([uint16 len][bytes] records; lengths
 *         vary with the vector type / element level).  Pass 1 only
 *         READS index pages: a tuple may only be overwritten after
 *         its record is safely in the temp file, so nothing on
 *         disk is modified until pass 2 starts (correctness key of
 *         the in-place rewrite).  The reads are QD1 random old-page
 *         accesses; PrefetchBuffer starts the page
 *         ATL_REPACK_PASS1_PAGE_AHEAD tuples ahead, and the
 *         relocation-map buckets of a NeighborTuple are touched
 *         before its dependent lookups (both pure hints).
 *
 *       pass 2 (rewrite): zero-reinit every block of the new
 *         layout in ascending order (RBM_ZERO_AND_LOCK for blocks
 *         that already exist, HnswNewBuffer to extend) and fill it
 *         sequentially from the temp files with PageAddItem,
 *         linking opaque->nextblkno.  Each page is verified while
 *         it is still locked and filled in memory (tuple counts,
 *         types, lengths, pointer ranges, 100 spot payload hashes),
 *         so no second read of the new index is needed.  When the
 *         new layout is smaller than the old one, RelationTruncate
 *         drops the tail (safe: the build transaction owns the
 *         index exclusively; metapage block 0 is never touched by
 *         the rewrite).
 *
 *       finish: remap the metapage entry point, point
 *         insertPage/neighborInsertPage at the two chain tails and
 *         mark atl_build_status = ATL_BUILD_COMPLETED.
 *
 * Error semantics -- deliberately different per stage:
 *   Stages 1-3 only READ the materialized vanilla index, so any
 *   ERROR is caught in AtlRepackMain and downgraded to a WARNING;
 *   the index stays complete and vanilla-usable.  Stage 4 has NO
 *   catch-and-continue: once pass 2 starts overwriting pages in
 *   place, the vanilla layout no longer exists as a fallback, and
 *   a half-rewritten index (old pointers into relocated pages)
 *   would be corrupt.  Any stage 4 ERROR must abort the whole
 *   CREATE INDEX; the transaction abort discards the half-built
 *   index, which is the only crash-safe outcome.
 *
 * Optimizations over the naive form (all three required by the P2
 * design):
 *   1. Greedy ef=1 on upper layers (see above).
 *   2. Early-stop convergence: every 50 traced queries, the top-K
 *      partner sets of 1000 fixed random counter rows are compared
 *      with the previous snapshot via Jaccard similarity; two
 *      consecutive averages >= 0.95 stop the trace.
 *   3. Layer-0 prefetch: after a candidate's neighbor list is
 *      expanded, all not-yet-visited ElementTuple pages are passed
 *      to PrefetchBuffer before the per-tuple ReadBuffer loop.
 *
 * Memory: everything lives in buildstate->repack_context (deleted
 * on exit, paired), checked against hnsw.atl_max_memory at the
 * ID-map, counter-allocation, per-50-queries, post-packing and
 * stage 4 (mapping / post-extract / post-rewrite) checkpoints.
 * The pass 1 BufFiles live on disk, not in the budget; their size
 * is only reported in the log.
 * ---------------------------------------------------------------- */

#include "postgres.h"

#include <math.h>

#include "access/xact.h"
#include "catalog/storage.h"
#include "common/relpath.h"
#include "hnsw.h"
#include "hnswrepack.h"
#include "lib/pairingheap.h"
#include "lib/simplehash.h"
#include "miscadmin.h"
#include "portability/instr_time.h"
#include "storage/buffile.h"
#include "storage/bufmgr.h"
#include "storage/fd.h"
#include "utils/datum.h"
#include "utils/memutils.h"
#include "utils/rel.h"

/* GUC variables -- defined here, declared extern in hnswrepack.h,
 * registered in hnsw.c HnswInit() */
bool		atl_repack = false;

/* Convergence early-stop parameters (optimization 2) */
#define ATL_REPACK_CONV_INTERVAL	50		/* check every N queries */
#define ATL_REPACK_CONV_ROWS		1000	/* fixed random rows to compare */
#define ATL_REPACK_CONV_JACCARD	0.95	/* per-check average threshold */
#define ATL_REPACK_CONV_STREAK		2		/* consecutive checks required */

/* Trace buffer initial capacity (doubles as needed) */
#define ATL_REPACK_TRACE_INIT		4096

/*
 * Pass 1 prefetching (batch 2 optimizations).
 *
 * ATL_REPACK_PASS1_PAGE_AHEAD: while walking a packed write order in
 * pass 1, issue PrefetchBuffer for the OLD page of the tuple this many
 * positions ahead.  Pass 1 is a single-threaded, QD1 sequence of random
 * old-page reads; on direct I/O each read costs the full device latency.
 * The hint only overlaps those reads -- the read order, the tuples and
 * all remapping decisions are unchanged.  64-256 is effective; 128
 * keeps roughly 1 MB of lookahead in flight.
 *
 * ATL_REPACK_PREFETCH: flat-array prefetch for the relocation map
 * (batch 3 D5 replaced the hash buckets with indexed arrays).  On 100M
 * the 1.6 GB newloc array plus the per-page base array make every
 * neighbor-pointer lookup a likely TLB/DRAM miss; touching the base
 * entry and the dependent target first lets the loads overlap.  Pure
 * hint, no effect on lookups.
 */
#define ATL_REPACK_PASS1_PAGE_AHEAD	128

#if defined(__GNUC__) || defined(__clang__)
#define ATL_REPACK_PREFETCH(addr)	__builtin_prefetch(addr)
#else
#define ATL_REPACK_PREFETCH(addr)	((void) 0)
#endif

/* ----------------------------------------------------------------
 * Location keys and helper hashes
 * ---------------------------------------------------------------- */

/* Physical tuple location: (page, offset) of an index tuple */
typedef struct AtlPhysicalLoc
{
	BlockNumber	blkno;
	OffsetNumber offno;
}			AtlPhysicalLoc;

/* Strict lexicographic (blkno, offno) order of two locations */
static inline bool
AtlPhysicalLocLess(const AtlPhysicalLoc *a, const AtlPhysicalLoc *b)
{
	return a->blkno < b->blkno ||
		(a->blkno == b->blkno && a->offno < b->offno);
}

/* Location key: blkno in the high 32 bits, offno in the low ones */
static inline uint64
AtlRepackMakeKey(BlockNumber blkno, OffsetNumber offno)
{
	return ((uint64) blkno << 32) | (uint64) offno;
}

static inline BlockNumber
AtlRepackKeyBlkno(uint64 key)
{
	return (BlockNumber) (key >> 32);
}

static inline OffsetNumber
AtlRepackKeyOffno(uint64 key)
{
	return (OffsetNumber) (key & 0xFFFFFFFF);
}

/*
 * Stage 4 relocation map: old tuple ID -> new location key.
 *
 * Batch 3 D5 replaced the former (blkno, offno) simplehash (24 B per
 * bucket, ~2^28 buckets on 100M) with one flat uint64 array per chain,
 * indexed by the OLD physical tuple ID (1.6 GB for 200M tuples).  The
 * old ID of an arbitrary (blkno, offno) pointer is recovered O(1) from
 * the per-page ID bases recorded by AtlAssignPhysicalIds:
 *
 *     old_id = page_base[blkno] + (offno - FirstOffsetNumber)
 *
 * (IDs are handed out in (blkno, offno) order, every data page is pure
 * E or N and freshly built item IDs are contiguous, so the subtraction
 * is exact; stage 1 verifies both preconditions.)  Lookups no longer
 * hash, and the mapping build is a plain scatter newloc[old_id].
 */
typedef struct RepackChainMap
{
	const uint32 *page_base;	/* old blkno -> first old ID on that page;
								 * n_blocks + 1 entries (sentinel) */
	uint64	   *newloc;			/* old ID -> new (blkno, offno) key */
	uint32		n_slots;		/* old ID space size */
	BlockNumber	n_blocks;		/* old relation size */
	const char *label;			/* "ElementTuple" / "NeighborTuple" */
}			RepackChainMap;

/* Sampled heap TID -> sample index (used to resolve BuildCallback
 * samples to element locations during the ID-assignment scan) */
typedef struct RepackTidEntry
{
	ItemPointerData tid;
	AtlPhysicalLoc loc;		/* resolved element location, once found */
	bool		resolved;
	char		status;
}			RepackTidEntry;

/* Version-independent 64-bit finalizer (murmur3 style, same mixing
 * as hnswutils.c murmurhash64); only the small sampled-TID hash uses
 * it now (the stage 4 relocation hash was replaced by flat arrays) */
static inline uint32
AtlRepackHashLocation(uint64 key)
{
	key ^= key >> 33;
	key *= 0xff51afd7ed558ccd;
	key ^= key >> 33;
	key *= 0xc4ceb9fe1a85ec53;
	key ^= key >> 33;
	return (uint32) key;
}

static inline uint32
AtlRepackHashTid(ItemPointerData tid)
{
	uint64		key = AtlRepackMakeKey(ItemPointerGetBlockNumber(&tid),
									  ItemPointerGetOffsetNumber(&tid));

	return AtlRepackHashLocation(key);
}

#define SH_PREFIX repacktidhash
#define SH_ELEMENT_TYPE RepackTidEntry
#define SH_KEY_TYPE ItemPointerData
#define SH_KEY tid
#define SH_HASH_KEY(tb, key) AtlRepackHashTid(key)
#define SH_EQUAL(tb, a, b) ItemPointerEquals(&(a), &(b))
#define SH_SCOPE extern
#define SH_DECLARE
#include "lib/simplehash.h"

/* simplehash.h undefines all SH_* parameters on exit, so redefine
 * them before generating the implementation */
#define SH_PREFIX repacktidhash
#define SH_ELEMENT_TYPE RepackTidEntry
#define SH_KEY_TYPE ItemPointerData
#define SH_KEY tid
#define SH_HASH_KEY(tb, key) AtlRepackHashTid(key)
#define SH_EQUAL(tb, a, b) ItemPointerEquals(&(a), &(b))
#define SH_SCOPE extern
#define SH_DEFINE
#include "lib/simplehash.h"

/* ----------------------------------------------------------------
 * Physical maps produced by the ID-assignment scan
 * ---------------------------------------------------------------- */
typedef struct AtlPhysicalMaps
{
	uint32		n_elements;		/* ElementTuple count == element ID space */
	uint32		n_neighbors;		/* NeighborTuple count == neighbor ID space */
	AtlPhysicalLoc *element_loc; /* forward map: element id -> location */
	AtlPhysicalLoc *neighbor_loc;	/* forward map: neighbor id -> location */
	uint16	   *element_len;	/* element id -> MAXALIGNed tuple length */
	uint16	   *neighbor_len;	/* neighbor id -> MAXALIGNed tuple length */
	uint64		element_bytes;	/* total ElementTuple bytes seen (capacity) */
	uint64		neighbor_bytes;	/* total NeighborTuple bytes seen (capacity) */
	uint32		n_epages;		/* pages holding ElementTuples */
	uint32		n_npages;		/* pages holding NeighborTuples */
	BlockNumber	n_pages;			/* total data pages scanned */
	BlockNumber	n_blocks;			/* relation blocks at scan time */
	uint32	   *element_page_base;	/* blkno -> first element ID on page
									 * (D5: O(1) location -> old ID) */
	uint32	   *neighbor_page_base; /* blkno -> first neighbor ID on page */
}			AtlPhysicalMaps;

/* Per-run trace statistics */
typedef struct AtlRepackTraceStats
{
	int			queries;		/* sample queries completed */
	uint64		element_accesses;	/* ElementTuple reads recorded */
	uint64		neighbor_accesses;	/* NeighborTuple reads recorded */
}			AtlRepackTraceStats;

/* Return elapsed wall-clock time since start in milliseconds. */
static double
AtlRepackElapsedMilliseconds(instr_time start)
{
	instr_time	end;

	INSTR_TIME_SET_CURRENT(end);
	INSTR_TIME_SUBTRACT(end, start);

	return INSTR_TIME_GET_MILLISEC(end);
}

/* ----------------------------------------------------------------
 * BuildCallback sampling hook (zero extra scan cost)
 *
 * Standard Algorithm R reservoir over the heap TIDs of indexed
 * tuples.  Must be called from BuildCallback with the build (not
 * per-tuple temporary) memory context current.
 * ---------------------------------------------------------------- */
void
AtlRepackSampleHeaptid(HnswBuildState *buildstate, ItemPointer heaptid)
{
	if (!atl_repack)
		return;

	if (buildstate->repack_samples == NULL)
	{
		buildstate->repack_sample_cap = Max(atl_sample_queries, 1);
		buildstate->repack_samples =
			(ItemPointerData *) palloc((Size) buildstate->repack_sample_cap
									   * sizeof(ItemPointerData));
		buildstate->repack_n_samples = 0;
		buildstate->repack_samples_seen = 0;
	}

	buildstate->repack_samples_seen++;

	if (buildstate->repack_n_samples < buildstate->repack_sample_cap)
		buildstate->repack_samples[buildstate->repack_n_samples++] = *heaptid;
	else
	{
		uint64		j = (uint64) (RandomDouble()
								 * (double) buildstate->repack_samples_seen);

		if (j < (uint64) buildstate->repack_sample_cap)
			buildstate->repack_samples[j] = *heaptid;
	}
}

/* ----------------------------------------------------------------
 * AtlAssignPhysicalIds -- stage 3 pre-requisite
 *
 * Sequential scan over every index page (ReadBufferExtended,
 * RBM_NORMAL, offsets in ascending order).  Each tuple gets an ID
 * in (blkno, offno) order within its own type space; only the
 * forward (id -> location) arrays are built.  Because IDs are
 * handed out in physical scan order, both arrays are strictly
 * increasing in (blkno, offno) — the invariant that lets the
 * reverse direction (location -> id) be served by binary search
 * (AtlPhysicalMapsLookup) instead of a hash table, saving ~24
 * bytes of hash-entry overhead per tuple.  E/N is decided per
 * tuple by the type byte; the centralized storage guarantees pure
 * pages, which is cross-checked and counted.
 *
 * The same scan resolves the BuildCallback heaptid samples to
 * element locations (via the small sample TID hash) and keeps a
 * reservoir of element locations as a fallback query set for
 * parallel builds, where the per-worker samples are lost.
 * ---------------------------------------------------------------- */
static void
AtlAssignPhysicalIds(HnswBuildState *buildstate, AtlPhysicalMaps *maps,
					  repacktidhash_hash * sample_tidhash, int *n_resolved,
					  AtlPhysicalLoc * reservoir, int reservoir_cap,
					  int *n_reservoir, uint64 *elements_seen)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	BlockNumber	nblocks;
	uint32		e_cap = 4096;
	uint32		n_cap = 4096;

	maps->element_loc = (AtlPhysicalLoc *)
		MemoryContextAllocHuge(CurrentMemoryContext,
							   (Size) e_cap * sizeof(AtlPhysicalLoc));
	maps->neighbor_loc = (AtlPhysicalLoc *)
		MemoryContextAllocHuge(CurrentMemoryContext,
							   (Size) n_cap * sizeof(AtlPhysicalLoc));
	maps->element_len = (uint16 *)
		MemoryContextAllocHuge(CurrentMemoryContext,
							   (Size) e_cap * sizeof(uint16));
	maps->neighbor_len = (uint16 *)
		MemoryContextAllocHuge(CurrentMemoryContext,
							   (Size) n_cap * sizeof(uint16));

	nblocks = RelationGetNumberOfBlocksInFork(index, forkNum);

	/*
	 * Batch 3 D5: per-old-page ID bases.  page_base[blkno] is the ID the
	 * next tuple of that type on the page receives, i.e. the running
	 * count at page start; it turns an arbitrary old (blkno, offno)
	 * pointer back into its old ID in O(1) during stage 4:
	 *
	 *     old_id = page_base[blkno] + (offno - FirstOffsetNumber)
	 *
	 * This is exact because IDs are assigned in (blkno, offno) order,
	 * each data page holds one tuple type (centralized SEN storage),
	 * and a freshly built index has no unused ItemIds between offset 1
	 * and PageGetMaxOffsetNumber (checked below).  Two uint32 arrays
	 * cost 8 B per page (~78 MB on a 9.7M-page / 200M-tuple index)
	 * instead of 24 B per tuple for the former relocation hash.
	 */
	if ((Size) nblocks + 1 > MaxAllocSize / sizeof(uint32))
		elog(ERROR, "ATL repack: index has too many blocks for the stage 4 "
			 "relocation map (%u blocks)", nblocks);

	maps->n_blocks = nblocks;
	maps->element_page_base = (uint32 *)
		palloc(((Size) nblocks + 1) * sizeof(uint32));
	maps->neighbor_page_base = (uint32 *)
		palloc(((Size) nblocks + 1) * sizeof(uint32));
	maps->element_page_base[0] = 0;
	maps->neighbor_page_base[0] = 0;

	for (BlockNumber blkno = HNSW_HEAD_BLKNO; blkno < nblocks; blkno++)
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoffno;
		bool		page_has_e = false;
		bool		page_has_n = false;

		buf = ReadBufferExtended(index, forkNum, blkno, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);

		maxoffno = PageGetMaxOffsetNumber(page);

		/* Running IDs at page start: the O(1) reverse-map bases */
		maps->element_page_base[blkno] = maps->n_elements;
		maps->neighbor_page_base[blkno] = maps->n_neighbors;

		for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno++)
		{
			ItemId		iid = PageGetItemId(page, offno);
			Pointer		tup;
			Size		tuplen;
			AtlPhysicalLoc loc;

			/* Unused item ids can only appear after vacuum; the stage 4
			 * flat map cannot represent holes, so refuse them instead of
			 * silently mis-indexing.  A CREATE INDEX build never has
			 * any (item ids are appended contiguously). */
			if (!ItemIdIsUsed(iid))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: page %u has an unused item id at "
					 "offset %u; the flat stage 4 relocation map requires "
					 "contiguous item ids", blkno, offno);
			}

			tup = (Pointer) PageGetItem(page, iid);
			tuplen = ItemIdGetLength(iid);
			loc.blkno = blkno;
			loc.offno = offno;

			if (HnswIsElementTuple((HnswElementTuple) tup))
			{
				HnswElementTuple etup = (HnswElementTuple) tup;
				uint32		id = maps->n_elements++;

				if (id >= e_cap)
				{
					e_cap *= 2;
					maps->element_loc = (AtlPhysicalLoc *)
						repalloc_huge(maps->element_loc,
									  (Size) e_cap * sizeof(AtlPhysicalLoc));
					maps->element_len = (uint16 *)
						repalloc_huge(maps->element_len,
									  (Size) e_cap * sizeof(uint16));
				}
				maps->element_loc[id] = loc;
				maps->element_len[id] = (uint16) tuplen;

				maps->element_bytes += tuplen;

				/* Resolve sampled heap TIDs carried by this tuple */
				for (int i = 0; i < HNSW_HEAPTIDS; i++)
				{
					RepackTidEntry *te;

					if (!ItemPointerIsValid(&etup->heaptids[i]))
						break;

					te = repacktidhash_lookup(sample_tidhash, etup->heaptids[i]);
					if (te != NULL && !te->resolved)
					{
						te->loc = loc;
						te->resolved = true;
						(*n_resolved)++;
					}
				}

				/* Fallback reservoir over elements (parallel builds
				 * lose the per-worker heaptid samples) */
				(*elements_seen)++;
				if (*n_reservoir < reservoir_cap)
					reservoir[(*n_reservoir)++] = loc;
				else
				{
					uint64		j = (uint64) (RandomDouble() * (double) *elements_seen);

					if (j < (uint64) reservoir_cap)
						reservoir[j] = loc;
				}

				page_has_e = true;
			}
			else if (HnswIsNeighborTuple((HnswNeighborTuple) tup))
			{
				uint32		id = maps->n_neighbors++;

				if (id >= n_cap)
				{
					n_cap *= 2;
					maps->neighbor_loc = (AtlPhysicalLoc *)
						repalloc_huge(maps->neighbor_loc,
									  (Size) n_cap * sizeof(AtlPhysicalLoc));
					maps->neighbor_len = (uint16 *)
						repalloc_huge(maps->neighbor_len,
									  (Size) n_cap * sizeof(uint16));
				}
				maps->neighbor_loc[id] = loc;
				maps->neighbor_len[id] = (uint16) tuplen;

				maps->neighbor_bytes += tuplen;

				page_has_n = true;
			}
			else
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: unrecognized tuple type %u at (%u,%u) in index \"%s\"",
					 ((HnswElementTuple) tup)->type, blkno, offno,
					 RelationGetRelationName(index));
			}
		}

		if (page_has_e)
			maps->n_epages++;
		if (page_has_n)
			maps->n_npages++;

		/*
		 * The O(1) reverse map encodes a location as
		 * page_base[blkno] + (offno - 1), so a page must hold exactly one
		 * tuple type, with its items starting at offset 1.  The
		 * centralized storage guarantees this (the E and N chains have
		 * separate pages); reject anything else rather than silently
		 * computing wrong old IDs.
		 */
		if (page_has_e && page_has_n)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: page %u holds both ElementTuple and "
				 "NeighborTuple items; the flat stage 4 relocation map "
				 "requires pure pages", blkno);
		}

		UnlockReleaseBuffer(buf);
		maps->n_pages++;

		CHECK_FOR_INTERRUPTS();
	}

	/* Sentinel: first ID after the last block, so the rank check for
	 * the last data page has the same page_base[blkno + 1] bound */
	maps->element_page_base[nblocks] = maps->n_elements;
	maps->neighbor_page_base[nblocks] = maps->n_neighbors;

	/* Spot-check the strict (blkno, offno) ordering of both forward
	 * arrays over their prefix — it holds over the whole array by
	 * construction (IDs assigned in scan order), and the binary
	 * search in AtlPhysicalMapsLookup depends on it. */
	{
		uint32		check_n = Min(maps->n_elements, 1024);

		for (uint32 i = 1; i < check_n; i++)
			Assert(AtlPhysicalLocLess(&maps->element_loc[i - 1],
									   &maps->element_loc[i]));
		check_n = Min(maps->n_neighbors, 1024);
		for (uint32 i = 1; i < check_n; i++)
			Assert(AtlPhysicalLocLess(&maps->neighbor_loc[i - 1],
									   &maps->neighbor_loc[i]));
	}
}

/* ----------------------------------------------------------------
 * Trace recording helpers
 * ---------------------------------------------------------------- */

static inline double
AtlRepackDistance(Datum a, Datum b, HnswSupport *support)
{
	return DatumGetFloat8(FunctionCall2Coll(support->procinfo,
											support->collation, a, b));
}

static void
AtlRepackRecordTrace(AtlQueryTrace *trace, uint32 id, uint8 type, uint8 layer)
{
	if (trace->nentries >= trace->max_entries)
	{
		trace->max_entries *= 2;
		trace->entries = (AtlTraceEntry *)
			repalloc(trace->entries,
					 (Size) trace->max_entries * sizeof(AtlTraceEntry));
	}

	trace->entries[trace->nentries].tuple_id = id;
	trace->entries[trace->nentries].type = type;
	trace->entries[trace->nentries].layer = layer;
	trace->nentries++;
}

/* ----------------------------------------------------------------
 * AtlPhysicalMapsLookup
 *
 * Reverse direction of the ID maps: resolve a physical tuple
 * location to its ID.  AtlAssignPhysicalIds hands out IDs in
 * ascending (blkno, offno) scan order, so the forward array is
 * strictly increasing and the ID equals the found index — a binary
 * search replaces the former reverse hash (saving ~24 bytes of hash
 * entry per tuple per side; log2(n) ~ 17 comparisons per lookup at
 * a few million lookups per build is negligible).
 * ---------------------------------------------------------------- */
static uint32
AtlPhysicalMapsLookup(const AtlPhysicalLoc *locs, uint32 n_locs,
					   BlockNumber blkno, OffsetNumber offno)
{
	AtlPhysicalLoc target;
	uint32		lo = 0;
	uint32		hi = n_locs;

	target.blkno = blkno;
	target.offno = offno;

	while (lo < hi)
	{
		uint32		mid = lo + (hi - lo) / 2;

		if (AtlPhysicalLocLess(&locs[mid], &target))
			lo = mid + 1;
		else
			hi = mid;
	}

	if (lo >= n_locs || AtlPhysicalLocLess(&target, &locs[lo]))
		elog(ERROR, "ATL repack: tuple location (%u,%u) missing from the physical ID map",
			 blkno, offno);

	return lo;
}

/* ----------------------------------------------------------------
 * AtlRepackMakeElement
 *
 * Build an HnswElement from fields snapshotted while the tuple page
 * was still locked (the equivalent of HnswLoadElementFromTuple with
 * loadHeaptids=loadVec=false).  Splitting the snapshot from the
 * construction keeps every elog-capable call (ID map lookup, trace
 * buffer growth) off the buffer lock.
 * ---------------------------------------------------------------- */
static HnswElement
AtlRepackMakeElement(BlockNumber blkno, OffsetNumber offno, uint8 level,
					  uint8 version, BlockNumber neighborPage,
					  OffsetNumber neighborOffno)
{
	HnswElement e = HnswInitElementFromBlock(blkno, offno);

	e->level = level;
	e->deleted = 0;
	e->version = version;
	e->neighborPage = neighborPage;
	e->neighborOffno = neighborOffno;
	e->heaptidsLength = 0;
	return e;
}

/* ----------------------------------------------------------------
 * Search-layer comparators and candidates (disk mode, base=NULL)
 * ---------------------------------------------------------------- */

static int
AtlRepackCompareNearest(const pairingheap_node *a, const pairingheap_node *b,
						 void *arg)
{
	if (HnswGetSearchCandidateConst(c_node, a)->distance >
		HnswGetSearchCandidateConst(c_node, b)->distance)
		return -1;

	return 0;
}

static int
AtlRepackCompareFurthest(const pairingheap_node *a, const pairingheap_node *b,
						  void *arg)
{
	if (HnswGetSearchCandidateConst(w_node, a)->distance <
		HnswGetSearchCandidateConst(w_node, b)->distance)
		return -1;

	if (HnswGetSearchCandidateConst(w_node, a)->distance >
		HnswGetSearchCandidateConst(w_node, b)->distance)
		return 1;

	return 0;
}

static HnswSearchCandidate *
AtlRepackInitSearchCandidate(HnswElement element, double distance)
{
	char	   *base = NULL;	/* regular pointers, like all disk-mode code */
	HnswSearchCandidate *sc = palloc(sizeof(HnswSearchCandidate));

	HnswPtrStore(base, sc->element, element);
	sc->distance = distance;
	return sc;
}

/* ----------------------------------------------------------------
 * AtlRepackEntryCandidate
 *
 * Read the entry point's ElementTuple from disk, compute its
 * distance to q, load the graph fields needed for expansion, and
 * record the ElementTuple access.  Mirrors HnswEntryCandidate with
 * loadVec=false on the on-disk path (hnswutils.c).
 * ---------------------------------------------------------------- */
static HnswSearchCandidate *
AtlRepackEntryCandidate(Relation index, ForkNumber forkNum,
						 HnswElement entryPoint, HnswQuery *q,
						 HnswSupport *support, AtlPhysicalMaps *maps,
						 AtlQueryTrace *trace,
						 AtlRepackTraceStats *stats)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	double		distance;
	HnswSearchCandidate *sc;

	buf = ReadBufferExtended(index, forkNum, entryPoint->blkno, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, entryPoint->offno));
	if (!HnswIsElementTuple(etup))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: entry point (%u,%u) is not an ElementTuple",
			 entryPoint->blkno, entryPoint->offno);
	}

	distance = AtlRepackDistance(q->value, PointerGetDatum(&etup->data), support);

	/* Snapshot the fields needed for expansion (no vector copy) and
	 * release the page before any elog-capable call below */
	{
		uint8		entryLevel = etup->level;
		uint8		entryVersion = etup->version;
		BlockNumber entryNeighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
		OffsetNumber entryNeighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

		UnlockReleaseBuffer(buf);

		AtlRepackRecordTrace(trace,
							  AtlPhysicalMapsLookup(maps->element_loc,
													 maps->n_elements,
													 entryPoint->blkno,
													 entryPoint->offno),
							  ATL_TUPLE_ELEMENT, entryPoint->level);
		stats->element_accesses++;

		entryPoint->level = entryLevel;
		entryPoint->version = entryVersion;
		entryPoint->neighborPage = entryNeighborPage;
		entryPoint->neighborOffno = entryNeighborOffno;
	}

	sc = AtlRepackInitSearchCandidate(entryPoint, distance);
	return sc;
}

/* ----------------------------------------------------------------
 * AtlRepackSearchLayer
 *
 * On-disk re-implementation of HnswSearchLayer (hnswutils.c, disk
 * branch) that records every tuple access as a physical-ID trace
 * entry.  Differences from the vanilla function:
 *   - no in-memory branch, no insertion/vacuum special cases (the
 *     index is quiescent during the build)
 *   - NeighborTuple access recorded when a popped candidate's
 *     neighbor list is read from its centralized NeighborTuple
 *   - ElementTuple access recorded for every distance computation
 *     (the page read happens unconditionally, exactly like
 *     HnswLoadElementImpl)
 *   - optimization 3: at layer 0, the ElementTuple pages of all
 *     unvisited neighbors are batch-prefetched before the
 *     ReadBuffer loop
 *
 * Returns W as the entry-point list for the next lower layer.
 * ---------------------------------------------------------------- */
static List *
AtlRepackSearchLayer(Relation index, ForkNumber forkNum, HnswQuery *q,
					  List *ep, int ef, int lc, HnswSupport *support, int m,
					  AtlPhysicalMaps *maps, AtlQueryTrace *trace,
					  AtlRepackTraceStats *stats)
{
	List	   *w = NIL;
	pairingheap *C = pairingheap_allocate(AtlRepackCompareNearest, NULL);
	pairingheap *W = pairingheap_allocate(AtlRepackCompareFurthest, NULL);
	int			wlen = 0;
	visited_hash vh;
	visited_hash *v = &vh;
	ListCell   *cell;
	int			lm = HnswGetLayerM(m, lc);
	HnswUnvisited *unvisited = palloc(lm * sizeof(HnswUnvisited));
	int			unvisitedLength;

	/* Visited set keyed by element TIDs, like the on-disk search */
	v->tids = tidhash_create(CurrentMemoryContext, ef * m * 2, NULL);

	/* Add entry points to v, C and W */
	foreach(cell, ep)
	{
		char	   *base = NULL;	/* regular pointers, disk mode */
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(cell);
		HnswElement element = HnswPtrAccess(base, sc->element);
		ItemPointerData indextid;
		bool		found;

		ItemPointerSet(&indextid, element->blkno, element->offno);
		tidhash_insert(v->tids, indextid, &found);

		pairingheap_add(C, &sc->c_node);
		pairingheap_add(W, &sc->w_node);
		wlen++;
	}

	while (!pairingheap_is_empty(C))
	{
		HnswSearchCandidate *c;
		HnswSearchCandidate *f;
		char	   *base = NULL;	/* regular pointers, disk mode */
		HnswElement cElement;
		ItemPointerData indextids[HNSW_MAX_M * 2];
		bool		tidsLoaded;

		c = HnswGetSearchCandidate(c_node, pairingheap_remove_first(C));

		f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
		if (c->distance > f->distance)
			break;

		cElement = HnswPtrAccess(base, c->element);

		/*
		 * NeighborTuple access: read the popped candidate's neighbor
		 * list from its centralized NeighborTuple.  The page read
		 * happens even if the version check inside fails, so record
		 * the access unconditionally.
		 */
		tidsLoaded = HnswLoadNeighborTids(cElement, indextids, index, m, lm, lc);
		AtlRepackRecordTrace(trace,
							  AtlPhysicalMapsLookup(maps->neighbor_loc,
													 maps->n_neighbors,
													 cElement->neighborPage,
													 cElement->neighborOffno),
							  ATL_TUPLE_NEIGHBOR, (uint8) lc);
		stats->neighbor_accesses++;

		if (!tidsLoaded)
			continue;

		/* Collect unvisited neighbors */
		unvisitedLength = 0;
		for (int i = 0; i < lm; i++)
		{
			ItemPointer indextid = &indextids[i];
			bool		found;

			if (!ItemPointerIsValid(indextid))
				break;

			tidhash_insert(v->tids, *indextid, &found);

			if (!found)
				unvisited[unvisitedLength++].indextid = *indextid;
		}

		/*
		 * Optimization 3: at layer 0, batch-prefetch the ElementTuple
		 * pages of all unvisited neighbors before computing their
		 * distances.  PrefetchBuffer is advice-only and deduplicates
		 * against in-flight and cached pages itself.
		 */
		if (lc == 0)
		{
			for (int i = 0; i < unvisitedLength; i++)
				PrefetchBuffer(index, forkNum,
							   ItemPointerGetBlockNumber(&unvisited[i].indextid));
		}

		for (int i = 0; i < unvisitedLength; i++)
		{
			BlockNumber blkno = ItemPointerGetBlockNumber(&unvisited[i].indextid);
			OffsetNumber offno = ItemPointerGetOffsetNumber(&unvisited[i].indextid);
			bool		alwaysAdd = wlen < ef;
			Buffer		buf;
			Page		page;
			HnswElementTuple etup;
			HnswElement eElement;
			double		eDistance;

			f = HnswGetSearchCandidate(w_node, pairingheap_first(W));

			/*
			 * ElementTuple access: read the vector page and compute the
			 * distance (the read is unconditional in the vanilla path,
			 * so the trace entry is recorded before the admission test).
			 * The fields needed for expansion are snapshotted while the
			 * page is locked, and the page is released before any
			 * elog-capable call (ID map lookup, trace buffer growth).
			 */
			buf = ReadBufferExtended(index, forkNum, blkno, RBM_NORMAL, NULL);
			LockBuffer(buf, BUFFER_LOCK_SHARE);
			page = BufferGetPage(buf);

			etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			if (!HnswIsElementTuple(etup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: neighbor reference (%u,%u) is not an ElementTuple",
					 blkno, offno);
			}

			eDistance = AtlRepackDistance(q->value, PointerGetDatum(&etup->data),
										   support);

			{
				uint8		eLevel = etup->level;
				uint8		eVersion = etup->version;
				BlockNumber eNeighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
				OffsetNumber eNeighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

				UnlockReleaseBuffer(buf);

				AtlRepackRecordTrace(trace,
									  AtlPhysicalMapsLookup(maps->element_loc,
															 maps->n_elements,
															 blkno, offno),
									  ATL_TUPLE_ELEMENT, (uint8) lc);
				stats->element_accesses++;

				/* Admission test (same as HnswSearchLayer) */
				if (!(eDistance < f->distance || alwaysAdd))
					continue;

				/* Make robust to issues */
				if (eLevel < lc)
					continue;

				eElement = AtlRepackMakeElement(blkno, offno, eLevel, eVersion,
												 eNeighborPage, eNeighborOffno);
			}

			/* Create a new candidate */

			/* Create a new candidate */
			{
				HnswSearchCandidate *e = AtlRepackInitSearchCandidate(eElement, eDistance);

				pairingheap_add(C, &e->c_node);
				pairingheap_add(W, &e->w_node);
			}

			wlen++;

			/* Evict the furthest when W exceeds ef */
			if (wlen > ef)
				pairingheap_remove_first(W);
		}
	}

	/* Collect W into a list for the next layer's entry points */
	while (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *sc;

		sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
		w = lappend(w, sc);
	}

	pfree(unvisited);
	return w;
}

/* ----------------------------------------------------------------
 * AtlRepackTraceQuery
 *
 * One sampled query against the materialized index.  The query
 * vector is the sampled element's own vector (read from its
 * ElementTuple page).  Layer walk mirrors hnswscan.c GetScanItems:
 * greedy ef=1 down to layer 1, then layer 0 with
 * hnsw.atl_ef_search (optimization 1).  The finished trace is
 * folded into the shared bounded counters immediately.
 *
 * All allocations go to the caller's per-query context.
 * ---------------------------------------------------------------- */
static void
AtlRepackTraceQuery(Relation index, ForkNumber forkNum,
					 AtlPhysicalLoc * query_loc, HnswSupport *support, int m,
					 int ef_search, AtlPhysicalMaps *maps,
					 AtlAccumulator *acc, AtlRepackTraceStats *stats)
{
	HnswQuery	q;
	HnswElement entryPoint;
	List	   *ep;
	AtlQueryTrace trace;
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	Datum		value;

	/* Query vector: the sampled element's own vector */
	buf = ReadBufferExtended(index, forkNum, query_loc->blkno, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page,
										  PageGetItemId(page, query_loc->offno));
	if (!HnswIsElementTuple(etup))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: sample location (%u,%u) is not an ElementTuple",
			 query_loc->blkno, query_loc->offno);
	}

	value = datumCopy(PointerGetDatum(&etup->data), false, -1);

	UnlockReleaseBuffer(buf);

	q.value = value;

	/* Entry point from the metapage */
	entryPoint = HnswGetEntryPoint(index);
	if (entryPoint == NULL)
	{
		pfree(DatumGetPointer(value));
		elog(WARNING, "ATL repack: index has no entry point, skipping sample");
		return;
	}

	/* Transient trace buffer, folded and freed per query */
	trace.nentries = 0;
	trace.max_entries = ATL_REPACK_TRACE_INIT;
	trace.entries = (AtlTraceEntry *)
		palloc((Size) trace.max_entries * sizeof(AtlTraceEntry));

	ep = list_make1(AtlRepackEntryCandidate(index, forkNum, entryPoint, &q,
											 support, maps, &trace, stats));

	/* Upper layers: greedy ef=1 (vanilla query semantics) */
	for (int lc = entryPoint->level; lc >= 1; lc--)
	{
		List	   *w;

		w = AtlRepackSearchLayer(index, forkNum, &q, ep, 1, lc, support, m,
								  maps, &trace, stats);
		ep = w;
	}

	/* Layer 0: atl_ef_search */
	(void) AtlRepackSearchLayer(index, forkNum, &q, ep, ef_search, 0, support,
								 m, maps, &trace, stats);

	/* Fold into the bounded counters (same window/decay as ATL) */
	AtlFoldTraceIntoCounters(acc, &trace);
}

/* ----------------------------------------------------------------
 * Convergence early stop (optimization 2)
 * ---------------------------------------------------------------- */
typedef struct AtlRepackConvergence
{
	int			n_rows;			/* fixed random rows under observation */
	struct
	{
		bool		is_neighbor;	/* row from the neighbor counter set? */
		uint32		row;			/* row ID within its counter set */
	}		   *rows;
	int			topk;			/* K: partners compared per row */
	AtlSlot   *slot_scratch;	/* copy buffer for one row's M slots */
	uint32	   *curr_row;		/* top-K partner buffer of one row */
	uint32	   *prev;			/* previous snapshot: n_rows * topk */
	int		   *prev_lens;		/* previous snapshot set sizes */
	bool		has_prev;
	double		last_avg;
	int			streak;			/* consecutive checks >= threshold */
}			AtlRepackConvergence;

/* Sort counter slots by accumulated weight, descending */
static int
AtlRepackCompareSlotWeight(const void *a, const void *b)
{
	float		wa = ((const AtlSlot *) a)->weight;
	float		wb = ((const AtlSlot *) b)->weight;

	if (wa > wb)
		return -1;
	if (wa < wb)
		return 1;
	return 0;
}

/* Extract the row's current top-K partner set (by weight) */
static int
AtlRepackTopKPartners(AtlBoundedCounters *counters, uint32 row, int topk,
					   AtlSlot *slot_scratch, uint32 *out)
{
	const AtlSlot *slots;
	int			n_slots;
	int			n = 0;

	/*
	 * Collect only the non-empty slots before sorting.  Empty slots hold
	 * partner == ATL_EMPTY_SLOT and a NaN weight (0xFF initialization),
	 * which must never reach the weight comparator; filtering first also
	 * keeps the sorted order of the real slots identical to the old
	 * sort-everything-then-skip-empty form (empty 0-weight slots always
	 * sorted last there).  Run during trace collection, so the row is
	 * still in the sparse trace-phase shape; a row with no offers has
	 * zero slots, exactly like an all-empty dense row.
	 */
	AtlCountersGetRow(counters, row, &slots, &n_slots);

	for (int s = 0; s < n_slots; s++)
	{
		if (slots[s].partner != ATL_EMPTY_SLOT)
			slot_scratch[n++] = slots[s];
	}

	if (n > 1)
		qsort(slot_scratch, n, sizeof(AtlSlot),
			  AtlRepackCompareSlotWeight);

	if (n > topk)
		n = topk;

	for (int s = 0; s < n; s++)
		out[s] = slot_scratch[s].partner;

	return n;
}

/* Jaccard similarity of two small partner sets (K <= a few hundred) */
static double
AtlRepackJaccard(const uint32 *a, int na, const uint32 *b, int nb)
{
	int			inter = 0;

	if (na == 0 && nb == 0)
		return 1.0;				/* both cold: stable */

	for (int i = 0; i < na; i++)
		for (int j = 0; j < nb; j++)
			if (a[i] == b[j])
			{
				inter++;
				break;
			}

	return (double) inter / (double) (na + nb - inter);
}

static void
AtlRepackConvInit(AtlRepackConvergence *cv, AtlAccumulator *acc,
				   AtlConfig *config)
{
	int			n_target;
	int			n_e;
	int			n_n;
	int			max_m;

	cv->rows = NULL;
	cv->prev = NULL;
	cv->prev_lens = NULL;
	cv->slot_scratch = NULL;
	cv->curr_row = NULL;
	cv->has_prev = false;
	cv->last_avg = -1.0;
	cv->streak = 0;
	cv->n_rows = 0;

	if (acc->n_elements <= 0)
		return;

	cv->topk = Max(config->top_affinity, 1);

	/* Fixed random rows: split the budget evenly between the two
	 * counter sets, bounded by their row counts */
	n_target = Min(ATL_REPACK_CONV_ROWS, acc->n_elements + acc->n_neighbors);
	n_e = Min(n_target / 2, acc->n_elements);
	n_n = Min(n_target - n_e, acc->n_neighbors);
	n_e = Min(n_target - n_n, acc->n_elements);	/* give leftovers back */

	cv->n_rows = n_e + n_n;
	if (cv->n_rows == 0)
		return;

	cv->rows = palloc((Size) cv->n_rows * sizeof(*cv->rows));
	cv->prev = (uint32 *) palloc0((Size) cv->n_rows * cv->topk * sizeof(uint32));
	cv->prev_lens = (int *) palloc0((Size) cv->n_rows * sizeof(int));

	max_m = Max(acc->element_counters.m_slots, acc->neighbor_counters.m_slots);
	cv->slot_scratch = (AtlSlot *) palloc((Size) max_m * sizeof(AtlSlot));
	cv->curr_row = (uint32 *) palloc((Size) cv->topk * sizeof(uint32));

	for (int i = 0; i < n_e; i++)
	{
		cv->rows[i].is_neighbor = false;
		cv->rows[i].row = (uint32) (RandomDouble() * acc->n_elements);
	}
	for (int i = 0; i < n_n; i++)
	{
		cv->rows[n_e + i].is_neighbor = true;
		cv->rows[n_e + i].row = (uint32) (RandomDouble() * acc->n_neighbors);
	}

	elog(INFO, "ATL repack: convergence watch on %d fixed random rows "
		 "(%d element / %d neighbor, K=%d)",
		 cv->n_rows, n_e, n_n, cv->topk);
}

static void
AtlRepackConvDestroy(AtlRepackConvergence *cv)
{
	if (cv->rows != NULL)
		pfree(cv->rows);
	if (cv->prev != NULL)
		pfree(cv->prev);
	if (cv->prev_lens != NULL)
		pfree(cv->prev_lens);
	if (cv->slot_scratch != NULL)
		pfree(cv->slot_scratch);
	if (cv->curr_row != NULL)
		pfree(cv->curr_row);
}

/*
 * Take a snapshot of the watched rows' top-K sets and compare it
 * with the previous snapshot.  Returns true when the average
 * Jaccard similarity has been >= threshold for
 * ATL_REPACK_CONV_STREAK consecutive checks.
 */
static bool
AtlRepackCheckConvergence(AtlRepackConvergence *cv, AtlAccumulator *acc)
{
	double		sum = 0.0;
	int			n_compared = 0;

	if (cv->n_rows == 0)
		return false;

	for (int r = 0; r < cv->n_rows; r++)
	{
		AtlBoundedCounters *counters = cv->rows[r].is_neighbor
			? &acc->neighbor_counters
			: &acc->element_counters;
		int			len;

		if (cv->rows[r].row >= counters->n_rows)
			continue;

		len = AtlRepackTopKPartners(counters, cv->rows[r].row, cv->topk,
									 cv->slot_scratch, cv->curr_row);

		if (cv->has_prev)
		{
			sum += AtlRepackJaccard(cv->curr_row, len,
									 &cv->prev[(Size) r * cv->topk],
									 cv->prev_lens[r]);
			n_compared++;
		}

		memcpy(&cv->prev[(Size) r * cv->topk], cv->curr_row,
			   (Size) len * sizeof(uint32));
		cv->prev_lens[r] = len;
	}

	if (!cv->has_prev)
	{
		/* First snapshot: nothing to compare against yet */
		cv->has_prev = true;
		return false;
	}

	cv->last_avg = n_compared > 0 ? sum / (double) n_compared : 1.0;

	if (cv->last_avg >= ATL_REPACK_CONV_JACCARD)
		cv->streak++;
	else
		cv->streak = 0;

	return cv->streak >= ATL_REPACK_CONV_STREAK;
}

/* ----------------------------------------------------------------
 * Stage 4 -- in-place two-pass rewrite into the packed layout
 *
 * See the file header for the overall design.  Everything in this
 * section runs with buildstate->repack_context current, and any
 * ERROR propagates (no catch-and-continue): from pass 2 on, the
 * vanilla layout is gone and only a full CREATE INDEX abort is a
 * safe outcome.
 * ---------------------------------------------------------------- */

/* Packed write orders kept from stage 3 (physical-ID sequences in
 * page-major order, one per chain) */
typedef struct AtlRepackPacking
{
	uint32	   *e_order;		/* element IDs in packed write order */
	uint32	   *n_order;		/* neighbor IDs in packed write order */
	int			K_E;			/* logical E page capacity (packing) */
	int			K_N;			/* logical N page capacity (packing) */
	bool		valid;			/* both orders populated? */
}			AtlRepackPacking;

static void
AtlRepackInitPacking(AtlRepackPacking *pack)
{
	pack->e_order = NULL;
	pack->n_order = NULL;
	pack->K_E = 0;
	pack->K_N = 0;
	pack->valid = false;
}

/*
 * Flatten a packing result (pages of tuple IDs) into its page-major
 * write order, then free the packing structures.
 *
 * D8: pages[] only holds the materialized pages; the implicit
 * zero-weight singleton tail is recovered from page_assignment[] by
 * AtlFlattenPacking (ascending page ID == ascending tuple ID).
 */
static void
AtlRepackFlattenOrder(AtlPage **pages, const AtlPackingTail *tail,
					   const int *P, uint32 n_tuples, const char *label,
					   uint32 **out_order)
{
	uint32	   *order = (uint32 *) palloc((Size) n_tuples * sizeof(uint32));

	AtlFlattenPacking(pages, tail, P, n_tuples, label, order);
	*out_order = order;
}

/*
 * Count the counter rows with at least one monitored partner — the
 * dematerialized stand-in for the old matrix build's retained-rows
 * statistic (packing/refinement now extract top-K on demand from
 * the counters instead of reading a materialized matrix).
 *
 * D9: the count is maintained exactly by AtlOfferToCounters (a row
 * becomes non-empty on its first free-slot insert) and is finalized
 * while the CSR is built, so this is O(1) instead of an
 * n_rows x M scan.
 */
static uint32
AtlRepackCountNonEmptyRows(const AtlBoundedCounters *counters)
{
	Assert(counters->finalized);

	return counters->n_nonempty_rows;
}

/*
 * PageGetFreeSpace() of a freshly initialized HNSW data page:
 * PageInit lowers pd_upper past the opaque area and pd_lower to the
 * page header, and PageGetFreeSpace additionally reserves one
 * ItemIdData for the next insertion.  Each MAXALIGNed tuple of
 * length len consumes len + sizeof(ItemIdData) of it.
 */
#define AtlRepackFreshPageFree() \
	((int) (BLCKSZ - SizeOfPageHeaderData \
			- MAXALIGN(sizeof(HnswPageOpaqueData)) - sizeof(ItemIdData)))

/*
 * Simulate the space-based page fill of pass 2 for one chain in
 * packed order.  A tuple goes on the current page while it fits
 * (the same PageGetFreeSpace gate as the page fill itself),
 * otherwise the fill continues on the next block.  This is
 * deliberately NOT slot/K count arithmetic: NeighborTuple lengths
 * vary with the element level (and sparsevec ElementTuples with
 * nnz), so a page filled with K above-average tuples could overflow
 * and make PageAddItem fail mid-rewrite.
 *
 * Batch 3 D5: one pass instead of two.  The new location of every
 * packed position is scattered into newloc[old_id] (old_id == the ID
 * in order[], by construction) and the per-page tuple counts are
 * grown on demand, so the page count never has to be known up front.
 * The page-boundary arithmetic is byte-for-byte the former loop, so
 * the resulting layout is identical to the double pass (which ran
 * the same formula twice).
 *
 * Returns the per-page tuple counts (palloc'ed, *n_pages_out
 * entries), or NULL when n_ids == 0.  The caller owns the array.
 */
static uint16 *
AtlRepackPlanChain(const uint32 *order, uint32 n_ids,
					const uint16 *tuple_lens, BlockNumber start_blk,
					uint64 *newloc, int *n_pages_out)
{
	BlockNumber	blk = start_blk;
	OffsetNumber off = FirstOffsetNumber;
	int			free;
	int			n_pages = 1;
	int			cap = 1024;
	uint16	   *page_counts;

	if (n_ids == 0)
	{
		*n_pages_out = 0;
		return NULL;
	}

	free = AtlRepackFreshPageFree();
	page_counts = (uint16 *) palloc((Size) cap * sizeof(uint16));
	page_counts[0] = 0;

	for (uint32 s = 0; s < n_ids; s++)
	{
		uint32		id = order[s];
		uint16		len = tuple_lens[id];

		if (free < (int) len)
		{
			blk++;
			off = FirstOffsetNumber;
			free = AtlRepackFreshPageFree();
			n_pages++;
			if (n_pages > cap)
			{
				cap *= 2;
				page_counts = (uint16 *)
					repalloc(page_counts, (Size) cap * sizeof(uint16));
			}
			page_counts[n_pages - 1] = 0;
		}

		newloc[id] = AtlRepackMakeKey(blk, off);
		page_counts[n_pages - 1]++;

		off++;
		free -= ((int) len + (int) sizeof(ItemIdData));
	}

	*n_pages_out = n_pages;
	return page_counts;
}

/*
 * Old location -> old ID in O(1) (see the RepackChainMap comment).
 * page_base[blkno + 1] is the first ID after this page, so the rank
 * check proves the offset belongs to the page -- the same class of
 * validation the old location hash provided.  The caller has already
 * established that the pointer addresses this chain (E pointer for the
 * element map, N pointer for the neighbor map); a corrupt pointer
 * still gets a clear ERROR instead of an out-of-bounds access.
 */
static inline uint32
AtlRepackChainSlot(const RepackChainMap *cmap, BlockNumber blkno,
					OffsetNumber offno)
{
	uint32		slot;

	if (blkno < HNSW_HEAD_BLKNO || blkno >= cmap->n_blocks ||
		offno < FirstOffsetNumber)
		elog(ERROR, "ATL repack: %s pointer (%u,%u) is out of range",
			 cmap->label, blkno, offno);

	slot = cmap->page_base[blkno] + (uint32) (offno - FirstOffsetNumber);
	if (slot >= cmap->page_base[blkno + 1])
		elog(ERROR, "ATL repack: %s pointer (%u,%u) has no entry in the "
			 "stage 4 relocation map", cmap->label, blkno, offno);

	return slot;
}

/* Relocation lookup: old location -> new location key */
static inline uint64
AtlRepackRelocate(const RepackChainMap *cmap, BlockNumber blkno,
				   OffsetNumber offno)
{
	uint32		slot = AtlRepackChainSlot(cmap, blkno, offno);
	uint64		newkey = cmap->newloc[slot];

	if (newkey == UINT64_MAX)
		elog(ERROR, "ATL repack: %s pointer (%u,%u) (old ID %u) was not "
			 "assigned a new location", cmap->label, blkno, offno, slot);

	return newkey;
}

/* Remap one in-tuple pointer in place (old -> new location) */
static inline void
AtlRepackRemapTid(ItemPointer tid, const RepackChainMap *cmap)
{
	uint64		newkey = AtlRepackRelocate(cmap,
											ItemPointerGetBlockNumber(tid),
											ItemPointerGetOffsetNumber(tid));

	ItemPointerSet(tid, AtlRepackKeyBlkno(newkey), AtlRepackKeyOffno(newkey));
}

/*
 * Prefetch the flat relocation entry of one pointer (batch 2 D6a
 * adapted to the D5 arrays): the base-array load is itself a likely
 * miss on 100M, so it is issued first and the dependent newloc[]
 * address is prefetched right after.  Pure hint; the remap loop
 * performs the authoritative loads and checks.
 */
static inline void
AtlRepackPrefetchReloc(const RepackChainMap *cmap, BlockNumber blkno,
						OffsetNumber offno)
{
	uint32		slot;

	if (blkno < HNSW_HEAD_BLKNO || blkno >= cmap->n_blocks ||
		offno < FirstOffsetNumber)
		return;

	ATL_REPACK_PREFETCH(&cmap->page_base[blkno]);
	slot = cmap->page_base[blkno] + (uint32) (offno - FirstOffsetNumber);
	if (slot < cmap->page_base[blkno + 1])
		ATL_REPACK_PREFETCH(&cmap->newloc[slot]);
}

/*
 * PrefetchBuffer cannot be used while data files are opened with
 * O_DIRECT (debug_io_direct=data): mdprefetch asserts that
 * IO_DIRECT_DATA is clear, and its posix_fadvise(WILLNEED) readahead
 * fills the OS page cache that the O_DIRECT reads then bypass -- a
 * measured 1M pass 1 regression of 29.4s -> 36.0s.  Buffered builds
 * keep the hint (1M sb=128MB: 4.47s -> 3.98s), which is the shape of
 * the 100M target (74GiB index, buffered reads).
 */
static inline bool
AtlRepackPass1PrefetchAllowed(void)
{
#if PG_VERSION_NUM >= 160000
	return (io_direct_flags & IO_DIRECT_DATA) == 0;
#else
	return true;
#endif
}

/*
 * Pass 1 page-read prefetch: queue a read of the old page that the
 * packed order will visit ATL_REPACK_PASS1_PAGE_AHEAD positions from
 * now.  The sequential "last block" filter avoids re-issuing the hint
 * when the lookahead target is on the same old page as the previous
 * one.  Advice only: the actual ReadBuffer in the loop decides what
 * is read and waits for the result.
 */
static inline void
AtlRepackPrefetchAhead(Relation index, ForkNumber forkNum,
						const AtlPhysicalLoc *locs, const uint32 *order,
						uint32 n_ids, uint32 s, BlockNumber *last_blk)
{
	uint32		ahead;
	BlockNumber blkno;

	if (!AtlRepackPass1PrefetchAllowed())
		return;

	ahead = s + ATL_REPACK_PASS1_PAGE_AHEAD;
	if (ahead >= n_ids)
		return;

	blkno = locs[order[ahead]].blkno;
	if (blkno != *last_blk)
	{
		PrefetchBuffer(index, forkNum, blkno);
		*last_blk = blkno;
	}
}

/* FNV-1a 64 over bytes -- deterministic payload fingerprint for the
 * stage 4 spot checks (no elog-capable calls) */
#define ATL_REPACK_FNV_BASIS	UINT64CONST(14695981039346656037)

static uint64
AtlRepackHashBytes(uint64 h, const Pointer p, Size len)
{
	for (Size i = 0; i < len; i++)
	{
		h ^= (uint64) (unsigned char) p[i];
		h *= UINT64CONST(1099511628211);
	}
	return h;
}

/* Spot-check selection: spread over the packed write order */
#define ATL_REPACK_SPOT_HALF	50		/* per chain, 100 tuples total */

typedef struct AtlRepackSpots
{
	int			n_e;
	int			e_pos[ATL_REPACK_SPOT_HALF];	/* positions in e_order */
	uint64		e_hash[ATL_REPACK_SPOT_HALF];
	int			n_n;
	int			n_pos[ATL_REPACK_SPOT_HALF];	/* positions in n_order */
	uint64		n_hash[ATL_REPACK_SPOT_HALF];
}			AtlRepackSpots;

static void
AtlRepackPickSpots(AtlRepackSpots *spots, uint32 n_e, uint32 n_n)
{
	spots->n_e = Min(ATL_REPACK_SPOT_HALF, (int) n_e);
	spots->n_n = Min(ATL_REPACK_SPOT_HALF, (int) n_n);

	for (int j = 0; j < spots->n_e; j++)
	{
		spots->e_pos[j] = (int) (((uint64) j * n_e) / (uint64) spots->n_e);
		spots->e_hash[j] = 0;
	}
	for (int j = 0; j < spots->n_n; j++)
	{
		spots->n_pos[j] = (int) (((uint64) j * n_n) / (uint64) spots->n_n);
		spots->n_hash[j] = 0;
	}
}

/*
 * Write one temp-file record: [uint16 len][bytes].  Tuple lengths
 * vary (ElementTuple: vector datum size; NeighborTuple: element
 * level), so the length header is mandatory.
 */
static void
AtlRepackWriteRecord(BufFile *file, Pointer tup, uint16 len)
{
	BufFileWrite(file, &len, sizeof(uint16));
	BufFileWrite(file, tup, len);
}

/*
 * Read one temp-file record back.  BufFileReadExact raises a
 * data-corruption style ERROR on a short read.
 */
static uint16
AtlRepackReadRecord(BufFile *file, Pointer scratch)
{
	uint16		len;

	BufFileReadExact(file, &len, sizeof(uint16));
	if (len > HNSW_TUPLE_ALLOC_SIZE)
		elog(ERROR, "ATL repack: corrupt temp record length %u", len);
	BufFileReadExact(file, scratch, len);
	return len;
}

/* ----------------------------------------------------------------
 * Pass 1 extraction helpers.
 *
 * Each helper walks one chain's packed write order, reads the tuple
 * from its OLD location, remaps the internal pointers and appends
 * the rewritten bytes to `out` ([uint16 len][bytes] records, see
 * AtlRepackWriteRecord).
 *
 * `prefetch` state is local to the call: the lookahead is a hint
 * only and cannot change any extracted bytes.
 * ---------------------------------------------------------------- */
static void
AtlRepackExtractElements(Relation index, ForkNumber forkNum,
						  const uint32 *order, uint32 n_tuples,
						  const AtlPhysicalLoc *locs, const uint16 *lens,
						  const RepackChainMap *nmap,
						  AtlRepackSpots *spots, Pointer scratch,
						  BufFile *out)
{
	BlockNumber	prefetch_blk = InvalidBlockNumber;

	for (uint32 s = 0; s < n_tuples; s++)
	{
		uint32		id;
		AtlPhysicalLoc loc;
		uint16		expected_len;
		HnswElementTuple etup;
		Buffer		buf;
		Page		page;
		ItemId		iid;
		Size		tuplen;

		/* batch 2 D6b: start the read of the old page this order will
		 * reach ATL_REPACK_PASS1_PAGE_AHEAD positions later */
		AtlRepackPrefetchAhead(index, forkNum, locs, order, n_tuples, s,
								&prefetch_blk);

		id = order[s];
		loc = locs[id];
		expected_len = lens[id];

		buf = ReadBufferExtended(index, forkNum, loc.blkno, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);

		iid = PageGetItemId(page, loc.offno);
		tuplen = ItemIdGetLength(iid);
		if (tuplen != (Size) expected_len || tuplen > HNSW_TUPLE_ALLOC_SIZE)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: ElementTuple at (%u,%u) has length %zu, "
				 "expected %u -- index changed under the repack",
				 loc.blkno, loc.offno, tuplen, expected_len);
		}

		/* Copy the raw bytes and release the page before any
		 * elog-capable call below (mapping lookups, BufFileWrite) */
		memcpy(scratch, PageGetItem(page, iid), tuplen);
		UnlockReleaseBuffer(buf);

		etup = (HnswElementTuple) scratch;
		if (!HnswIsElementTuple(etup))
			elog(ERROR, "ATL repack: location (%u,%u) no longer holds an "
				 "ElementTuple", loc.blkno, loc.offno);

		/* neighbortid points at the centralized NeighborTuple */
		AtlRepackRemapTid(&etup->neighbortid, nmap);

		/* Spot-check fingerprint of the payload (neighbortid excluded) */
		for (int j = 0; j < spots->n_e; j++)
		{
			uint64		h;
			Size		skip;

			if (spots->e_pos[j] != (int) s)
				continue;
			h = AtlRepackHashBytes(ATL_REPACK_FNV_BASIS, scratch,
									offsetof(HnswElementTupleData, neighbortid));
			skip = offsetof(HnswElementTupleData, neighbortid)
				+ sizeof(ItemPointerData);
			h = AtlRepackHashBytes(h, scratch + skip, tuplen - skip);
			spots->e_hash[j] = h;
		}

		AtlRepackWriteRecord(out, scratch, expected_len);

		if ((s & 0x3FF) == 0)
			CHECK_FOR_INTERRUPTS();
	}
}

static void
AtlRepackExtractNeighbors(Relation index, ForkNumber forkNum,
						   const uint32 *order, uint32 n_tuples,
						   const AtlPhysicalLoc *locs, const uint16 *lens,
						   const RepackChainMap *emap,
						   AtlRepackSpots *spots, Pointer scratch,
						   BufFile *out)
{
	BlockNumber	prefetch_blk = InvalidBlockNumber;

	for (uint32 s = 0; s < n_tuples; s++)
	{
		uint32		id;
		AtlPhysicalLoc loc;
		uint16		expected_len;
		HnswNeighborTuple ntup;
		Buffer		buf;
		Page		page;
		ItemId		iid;
		Size		tuplen;

		/* batch 2 D6b: same page-read lookahead for the N chain */
		AtlRepackPrefetchAhead(index, forkNum, locs, order, n_tuples, s,
								&prefetch_blk);

		id = order[s];
		loc = locs[id];
		expected_len = lens[id];

		buf = ReadBufferExtended(index, forkNum, loc.blkno, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);

		iid = PageGetItemId(page, loc.offno);
		tuplen = ItemIdGetLength(iid);
		if (tuplen != (Size) expected_len || tuplen > HNSW_TUPLE_ALLOC_SIZE)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: NeighborTuple at (%u,%u) has length %zu, "
				 "expected %u -- index changed under the repack",
				 loc.blkno, loc.offno, tuplen, expected_len);
		}

		memcpy(scratch, PageGetItem(page, iid), tuplen);
		UnlockReleaseBuffer(buf);

		ntup = (HnswNeighborTuple) scratch;
		if (!HnswIsNeighborTuple(ntup))
			elog(ERROR, "ATL repack: location (%u,%u) no longer holds a "
				 "NeighborTuple", loc.blkno, loc.offno);

		/* batch 2 D6a (D5 flat-array form): touch the base-array entry
		 * and the dependent newloc entry of every valid pointer before
		 * the remap loop.  On 100M the 1.6 GB newloc array is a chain
		 * of random DRAM misses; the prefetch moves those loads ahead
		 * of the dependent arithmetic.  Purely a hint; results are
		 * unchanged. */
		for (int i = 0; i < ntup->count; i++)
		{
			ItemPointer tid = &ntup->indextids[i];

			if (ItemPointerIsValid(tid))
				AtlRepackPrefetchReloc(emap,
										ItemPointerGetBlockNumber(tid),
										ItemPointerGetOffsetNumber(tid));
		}

		/* Every valid neighbor entry points at an ElementTuple;
		 * invalid slots stay invalid (each layer pads its own segment) */
		for (int i = 0; i < ntup->count; i++)
		{
			if (ItemPointerIsValid(&ntup->indextids[i]))
				AtlRepackRemapTid(&ntup->indextids[i], emap);
		}

		/* Spot-check fingerprint of the final (remapped) bytes */
		for (int j = 0; j < spots->n_n; j++)
		{
			if (spots->n_pos[j] == (int) s)
				spots->n_hash[j] = AtlRepackHashBytes(ATL_REPACK_FNV_BASIS,
													  scratch, tuplen);
		}

		AtlRepackWriteRecord(out, scratch, expected_len);

		if ((s & 0x3FF) == 0)
			CHECK_FOR_INTERRUPTS();
	}
}

/* ----------------------------------------------------------------
 * Stage 4 verification, folded into pass 2 (batch 2 D4).
 *
 * Every page is checked while it is still exclusively locked and
 * filled in memory, right before MarkBufferDirty -- the former
 * separate pass re-read all pages (9.7M on 100M) only to inspect the
 * bytes pass 2 had just produced.  The checked items and their ERROR
 * semantics are exactly the former AtlRepackVerifyLayout's:
 *   - per-page tuple counts match the planned fill,
 *   - every tuple has its planned type and recorded length,
 *   - every etup->neighbortid / valid ntup->indextids[] entry falls
 *     inside the other chain's new page range at a slot that was
 *     actually filled (mapping closure),
 *   - the payload of the spot-checked tuples (hashed in pass 1)
 *     survived the round trip byte for byte.
 * The total tuple counts are checked by the caller after each chain.
 * Any violation raises ERROR, which aborts the CREATE INDEX (see the
 * error-semantics note in the file header).  Folding the checks into
 * pass 2 changes only WHEN the error is raised (mid-rewrite instead
 * of after the metapage finish); both paths abort the transaction,
 * and the half-rewritten layout is not a usable fallback either way.
 * ---------------------------------------------------------------- */
typedef struct AtlRepackVerifyCtx
{
	AtlPhysicalMaps *maps;
	AtlRepackPacking *pack;
	AtlRepackSpots *spots;
	BlockNumber	e_start;
	BlockNumber	n_start;
	int			e_pages;
	int			n_pages;
	const uint16 *ecounts;
	const uint16 *ncounts;
	int			e_cursor;		/* next unchecked E spot */
	int			n_cursor;		/* next unchecked N spot */
	int			spots_passed;	/* both chains */
	uint64		ptr_checks;		/* valid neighbor pointers checked */
}			AtlRepackVerifyCtx;

/*
 * Verify one freshly filled page.  Called with the page buffer locked
 * exclusively but not yet dirty; expected counts/order come from the
 * stage 4 planning arrays and the spot fingerprints were recorded in
 * pass 1.  Errors unlock the buffer before elog, like the former
 * standalone verifier did.  pos_base is the packed position of this
 * page's first tuple (cursor for the spot-check arrays).
 */
static void
AtlRepackVerifyFilledPage(Buffer buf, Page page, BlockNumber blkno,
						   int n_tuples, bool element_chain, uint32 pos_base,
						   AtlRepackVerifyCtx *ctx)
{
	OffsetNumber maxoffno = PageGetMaxOffsetNumber(page);
	uint32		pos = pos_base;

	if (maxoffno != (OffsetNumber) n_tuples)
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: verification failed: new %s block %u "
			 "holds %u tuples, expected %u",
			 element_chain ? "E" : "N", blkno, maxoffno, n_tuples);
	}

	for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno++)
	{
		ItemId		iid = PageGetItemId(page, offno);

		if (element_chain)
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, iid);
			BlockNumber	nt_blk;
			OffsetNumber nt_off;

			if (!HnswIsElementTuple(etup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: E block %u "
					 "offset %u is not an ElementTuple", blkno, offno);
			}

			if (ItemIdGetLength(iid) !=
				(Size) ctx->maps->element_len[ctx->pack->e_order[pos]])
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: ElementTuple at "
					 "(%u,%u) has length %u, expected %u",
					 blkno, offno, (uint32) ItemIdGetLength(iid),
					 ctx->maps->element_len[ctx->pack->e_order[pos]]);
			}

			/* neighbortid must land on a filled slot of the new N chain */
			nt_blk = ItemPointerGetBlockNumber(&etup->neighbortid);
			nt_off = ItemPointerGetOffsetNumber(&etup->neighbortid);
			if (!ItemPointerIsValid(&etup->neighbortid) ||
				nt_blk < ctx->n_start ||
				nt_blk >= ctx->n_start + (BlockNumber) ctx->n_pages ||
				nt_off < FirstOffsetNumber ||
				nt_off > (OffsetNumber) ctx->ncounts[nt_blk - ctx->n_start])
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: neighbortid "
					 "(%u,%u) of the ElementTuple at (%u,%u) is outside the "
					 "rewritten NeighborTuple chain",
					 nt_blk, nt_off, blkno, offno);
			}

			/* Spot check: payload hash (neighbortid excluded -- it was
			 * remapped) must match the pass 1 fingerprint */
			if (ctx->e_cursor < ctx->spots->n_e &&
				ctx->spots->e_pos[ctx->e_cursor] == (int) pos)
			{
				uint64		h = AtlRepackHashBytes(ATL_REPACK_FNV_BASIS,
													(Pointer) etup,
													offsetof(HnswElementTupleData, neighbortid));
				Size		skip = offsetof(HnswElementTupleData, neighbortid)
				+	sizeof(ItemPointerData);

				h = AtlRepackHashBytes(h, (Pointer) etup + skip,
										ItemIdGetLength(iid) - skip);
				if (h != ctx->spots->e_hash[ctx->e_cursor])
				{
					UnlockReleaseBuffer(buf);
					elog(ERROR, "ATL repack: verification failed: payload of "
						 "the spot-checked ElementTuple at (%u,%u) changed "
						 "during the rewrite", blkno, offno);
				}
				ctx->spots_passed++;
				ctx->e_cursor++;
			}
		}
		else
		{
			HnswNeighborTuple ntup = (HnswNeighborTuple) PageGetItem(page, iid);

			if (!HnswIsNeighborTuple(ntup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: N block %u "
					 "offset %u is not a NeighborTuple", blkno, offno);
			}

			if (ItemIdGetLength(iid) !=
				(Size) ctx->maps->neighbor_len[ctx->pack->n_order[pos]])
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: NeighborTuple at "
					 "(%u,%u) has length %u, expected %u",
					 blkno, offno, (uint32) ItemIdGetLength(iid),
					 ctx->maps->neighbor_len[ctx->pack->n_order[pos]]);
			}

			/* Every valid neighbor pointer must land on a filled slot of
			 * the new E chain (mapping closure).  Invalid slots can occur
			 * mid-list (each layer pads its own segment), so all count
			 * entries are inspected, not just a prefix. */
			for (int i = 0; i < ntup->count; i++)
			{
				ItemPointer	tid = &ntup->indextids[i];
				BlockNumber	t_blk;
				OffsetNumber t_off;

				if (!ItemPointerIsValid(tid))
					continue;

				t_blk = ItemPointerGetBlockNumber(tid);
				t_off = ItemPointerGetOffsetNumber(tid);
				if (t_blk < ctx->e_start ||
					t_blk >= ctx->e_start + (BlockNumber) ctx->e_pages ||
					t_off < FirstOffsetNumber ||
					t_off > (OffsetNumber) ctx->ecounts[t_blk - ctx->e_start])
				{
					UnlockReleaseBuffer(buf);
					elog(ERROR, "ATL repack: verification failed: neighbor "
						 "pointer (%u,%u) of the NeighborTuple at (%u,%u) is "
						 "outside the rewritten ElementTuple chain",
						 t_blk, t_off, blkno, offno);
				}
				ctx->ptr_checks++;
			}

			/* Spot check: full tuple bytes (pointers already remapped in
			 * pass 1) must match the pass 1 fingerprint */
			if (ctx->n_cursor < ctx->spots->n_n &&
				ctx->spots->n_pos[ctx->n_cursor] == (int) pos)
			{
				uint64		h = AtlRepackHashBytes(ATL_REPACK_FNV_BASIS,
													(Pointer) ntup,
													ItemIdGetLength(iid));

				if (h != ctx->spots->n_hash[ctx->n_cursor])
				{
					UnlockReleaseBuffer(buf);
					elog(ERROR, "ATL repack: verification failed: content of "
						 "the spot-checked NeighborTuple at (%u,%u) changed "
						 "during the rewrite", blkno, offno);
				}
				ctx->spots_passed++;
				ctx->n_cursor++;
			}
		}

		pos++;
	}
}

/*
 * Zero-reinit one block of the new layout and fill it sequentially
 * from its temp file.  Existing blocks are recycled with
 * RBM_ZERO_AND_LOCK (no disk read, page zeroed in memory); blocks
 * past the old relation end come from HnswNewBuffer (P_NEW).  The
 * caller passes the next chain block for opaque->nextblkno linking
 * (InvalidBlockNumber terminates the chain, matching CreateGraphPages:
 * the E and N chains are never linked to each other).
 */
static void
AtlRepackFillPage(Relation index, ForkNumber forkNum, BlockNumber blkno,
				   BlockNumber old_nblocks, BlockNumber nextblkno,
				   BufFile *file, int n_tuples, Pointer scratch,
				   bool element_chain, uint32 pos_base,
				   AtlRepackVerifyCtx *vctx)
{
	Buffer		buf;
	Page		page;

	if (blkno < old_nblocks)
		buf = ReadBufferExtended(index, forkNum, blkno, RBM_ZERO_AND_LOCK, NULL);
	else
		buf = HnswNewBuffer(index, forkNum);

	if (BufferGetBlockNumber(buf) != blkno)
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: page allocation returned block %u, "
			 "expected %u", BufferGetBlockNumber(buf), blkno);
	}

	page = BufferGetPage(buf);
	HnswInitPage(buf, page);
	HnswPageGetOpaque(page)->nextblkno = nextblkno;

	for (int i = 0; i < n_tuples; i++)
	{
		uint16		len = AtlRepackReadRecord(file, scratch);
		OffsetNumber offno = PageAddItem(page, (Item) scratch, len,
										 InvalidOffsetNumber, false, false);

		if (offno != (OffsetNumber) (FirstOffsetNumber + i))
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: tuple %d of new block %u landed at "
				 "offset %u", i, blkno, offno);
		}
	}

	/* Inspect the page while it is locked and still dirty in memory;
	 * this replaces the former full re-read of the new index */
	AtlRepackVerifyFilledPage(buf, page, blkno, n_tuples, element_chain,
							   pos_base, vctx);

	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);

	/* No buffer locks are held here */
	CHECK_FOR_INTERRUPTS();
}

/* ----------------------------------------------------------------
 * AtlRewritePackedLayout -- stage 4 driver
 * ---------------------------------------------------------------- */
static void
AtlRewritePackedLayout(HnswBuildState *buildstate, AtlPhysicalMaps *maps,
						AtlRepackPacking *pack)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlConfig	cfg;
	uint64	   *element_newloc;
	uint64	   *neighbor_newloc;
	RepackChainMap emap;
	RepackChainMap nmap;
	BlockNumber	old_nblocks;
	BlockNumber	e_start = HNSW_HEAD_BLKNO;
	BlockNumber	n_start;
	int			e_pages;
	int			n_pages;
	uint16	   *ecounts;
	uint16	   *ncounts;
	BlockNumber	new_nblocks;
	HnswElement	entryPoint;
	uint64		entry_newkey = 0;
	Pointer		scratch;
	BufFile    *efile = NULL;
	BufFile    *nfile = NULL;
	AtlRepackSpots spots;
	uint64		e_temp_bytes = 0;
	uint64		n_temp_bytes = 0;
	uint64		peak_mem = 0;
	instr_time	total_start;
	instr_time	stage_start;
	double		mapping_ms;
	double		pass1_ms;
	double		pass2_ms;
	double		truncate_ms;
	double		verify_ms;
	AtlRepackVerifyCtx vctx;

	AtlPopulateConfig(&cfg);
	INSTR_TIME_SET_CURRENT(total_start);

	elog(INFO, "ATL repack: stage 4 rewriting the index in packed order "
		 "(two-pass, in-place; K_E=%d K_N=%d)", pack->K_E, pack->K_N);

	old_nblocks = RelationGetNumberOfBlocksInFork(index, forkNum);

	/* Snapshot the old entry point before any page is overwritten
	 * (the metapage itself is block 0 and never rewritten, but read
	 * it up front so pass 2 needs no metapage dependency) */
	entryPoint = HnswGetEntryPoint(index);
	if (entryPoint == NULL)
		elog(ERROR, "ATL repack: stage 4 requires an entry point");

	/* Nothing to release between stages 3 and 4 anymore: the former
	 * (location -> id) reverse hashes are gone, and stage 4 reads the
	 * forward arrays (id -> location, length) through to the end */

	/* ------------------------------------------------------------
	 * Step A: new-location assignment and the old->new map.
	 * New layout convention: the E chain is contiguous from
	 * HNSW_HEAD_BLKNO, the N chain contiguous right after it.  (The
	 * OLD vanilla layout instead interleaves both chains --
	 * CreateGraphPages allocates the first E and N pages
	 * back-to-back -- which is why old chain starts are never
	 * assumed anywhere in stage 4; reads go through the per-ID
	 * location map and writes define a fresh layout.)
	 * ------------------------------------------------------------ */
	INSTR_TIME_SET_CURRENT(stage_start);

	/*
	 * D5 flat relocation arrays.  newloc[old_id] receives the new key
	 * from AtlRepackPlanChain; the 0xFF fill marks "never assigned"
	 * so a duplicate or missing packed ID (which would break the
	 * old->new bijection) is caught below instead of silently
	 * relocating pointers to block 0/offset 0.
	 */
	if ((Size) maps->n_elements > MaxAllocSize / sizeof(uint64) ||
		(Size) maps->n_neighbors > MaxAllocSize / sizeof(uint64))
		elog(ERROR, "ATL repack: stage 4 relocation arrays are too large");

	element_newloc = (uint64 *) palloc((Size) maps->n_elements * sizeof(uint64));
	neighbor_newloc = (uint64 *) palloc((Size) maps->n_neighbors * sizeof(uint64));
	memset(element_newloc, 0xFF,
		   (Size) maps->n_elements * sizeof(uint64));
	memset(neighbor_newloc, 0xFF,
		   (Size) maps->n_neighbors * sizeof(uint64));

	emap.page_base = maps->element_page_base;
	emap.newloc = element_newloc;
	emap.n_slots = maps->n_elements;
	emap.n_blocks = maps->n_blocks;
	emap.label = "ElementTuple";
	nmap = emap;
	nmap.page_base = maps->neighbor_page_base;
	nmap.newloc = neighbor_newloc;
	nmap.n_slots = maps->n_neighbors;
	nmap.label = "NeighborTuple";

	ecounts = AtlRepackPlanChain(pack->e_order, maps->n_elements,
								  maps->element_len, e_start,
								  element_newloc, &e_pages);

	n_start = e_start + (BlockNumber) e_pages;
	ncounts = AtlRepackPlanChain(pack->n_order, maps->n_neighbors,
								  maps->neighbor_len, n_start,
								  neighbor_newloc, &n_pages);

	/* Every old ID must have received exactly one new location.  A
	 * duplicate ID in a packed order leaves its slot (and some other
	 * ID) unassigned; the old hash detected the duplicate directly,
	 * this scan detects the same broken bijection. */
	{
		uint32		missing = 0;

		for (uint32 i = 0; i < maps->n_elements; i++)
			if (element_newloc[i] == UINT64_MAX)
				missing++;
		for (uint32 i = 0; i < maps->n_neighbors; i++)
			if (neighbor_newloc[i] == UINT64_MAX)
				missing++;
		if (missing > 0)
			elog(ERROR, "ATL repack: stage 4 relocation map is incomplete "
				 "(%u of %u old tuple IDs unassigned; the packed order "
				 "duplicated or dropped IDs)",
				 missing, maps->n_elements + maps->n_neighbors);
	}

	/* Resolve the metapage entry point while the map is alive */
	entry_newkey = AtlRepackRelocate(&emap, entryPoint->blkno,
									  entryPoint->offno);

	mapping_ms = AtlRepackElapsedMilliseconds(stage_start);
	elog(INFO, "ATL repack: relocation map built in %.3f ms: "
		 "new layout E-pages=%d + N-pages=%d (old data pages %u)",
		 mapping_ms, e_pages, n_pages, maps->n_pages);

	/* Checkpoint: relocation map */
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack stage 4 relocation map");

	/* ------------------------------------------------------------
	 * Pass 1: extract (old pages -> temp files).
	 * Reads every tuple in packed order from its OLD location,
	 * remaps the internal pointers to the new layout and appends the
	 * rewritten bytes to the per-chain BufFile.  Nothing on disk is
	 * modified in this pass -- a tuple's page may only be overwritten
	 * (in pass 2) once its record is safely on the temp file.
	 * ------------------------------------------------------------ */
	INSTR_TIME_SET_CURRENT(stage_start);

	scratch = (Pointer) palloc(HNSW_TUPLE_ALLOC_SIZE);

	/* One BufFile per chain over the full packed orders */
	efile = BufFileCreateTemp(false);
	nfile = BufFileCreateTemp(false);
	AtlRepackPickSpots(&spots, maps->n_elements, maps->n_neighbors);

	AtlRepackExtractElements(index, forkNum, pack->e_order,
							  maps->n_elements, maps->element_loc,
							  maps->element_len, &nmap, &spots,
							  scratch, efile);

	AtlRepackExtractNeighbors(index, forkNum, pack->n_order,
							   maps->n_neighbors, maps->neighbor_loc,
							   maps->neighbor_len, &emap, &spots,
							   scratch, nfile);

	e_temp_bytes = (uint64) BufFileSize(efile);
	n_temp_bytes = (uint64) BufFileSize(nfile);

	pass1_ms = AtlRepackElapsedMilliseconds(stage_start);
	elog(INFO, "ATL repack: pass 1 extracted %u + %u tuples in %.3f ms; "
		 "temp files: E %.1f MB + N %.1f MB on disk (not counted against "
		 "the memory budget)",
		 maps->n_elements, maps->n_neighbors, pass1_ms,
		 (double) e_temp_bytes / (1024.0 * 1024.0),
		 (double) n_temp_bytes / (1024.0 * 1024.0));

	/* Verification state for the inline pass 2 checks (D4) */
	memset(&vctx, 0, sizeof(vctx));
	vctx.maps = maps;
	vctx.pack = pack;
	vctx.spots = &spots;
	vctx.e_start = e_start;
	vctx.n_start = n_start;
	vctx.e_pages = e_pages;
	vctx.n_pages = n_pages;
	vctx.ecounts = ecounts;
	vctx.ncounts = ncounts;

	/* ------------------------------------------------------------
	 * Pass 2: rewrite (temp files -> index pages, new layout).
	 * From here on the vanilla layout is destroyed in place; any
	 * failure must abort the whole CREATE INDEX.
	 * ------------------------------------------------------------ */
	INSTR_TIME_SET_CURRENT(stage_start);

	if (BufFileSeek(efile, 0, 0, SEEK_SET) != 0)
		elog(ERROR, "ATL repack: cannot rewind the ElementTuple temp file");

	/* Checkpoint: extraction done */
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack stage 4 extraction");

	{
		uint32		e_pos_base = 0;
		uint32		n_pos_base = 0;

		for (int p = 0; p < e_pages; p++)
		{
			AtlRepackFillPage(index, forkNum, e_start + (BlockNumber) p,
							   old_nblocks,
							   (p + 1 < e_pages) ? e_start + (BlockNumber) (p + 1)
							   : InvalidBlockNumber,
							   efile, ecounts[p], scratch,
							   true, e_pos_base, &vctx);
			e_pos_base += ecounts[p];
		}

		if (e_pos_base != maps->n_elements)
			elog(ERROR, "ATL repack: verification failed: %u ElementTuples on "
				 "the new E chain, expected %u", e_pos_base, maps->n_elements);

		if (BufFileSeek(nfile, 0, 0, SEEK_SET) != 0)
			elog(ERROR, "ATL repack: cannot rewind the NeighborTuple temp file");

		for (int p = 0; p < n_pages; p++)
		{
			AtlRepackFillPage(index, forkNum, n_start + (BlockNumber) p,
							   old_nblocks,
							   (p + 1 < n_pages) ? n_start + (BlockNumber) (p + 1)
							   : InvalidBlockNumber,
							   nfile, ncounts[p], scratch,
							   false, n_pos_base, &vctx);
			n_pos_base += ncounts[p];
		}

		if (n_pos_base != maps->n_neighbors)
			elog(ERROR, "ATL repack: verification failed: %u NeighborTuples on "
				 "the new N chain, expected %u", n_pos_base, maps->n_neighbors);
	}

	BufFileClose(efile);
	BufFileClose(nfile);

	pass2_ms = AtlRepackElapsedMilliseconds(stage_start);
	elog(INFO, "ATL repack: pass 2 rewrote %d + %d pages in %.3f ms",
		 e_pages, n_pages, pass2_ms);

	/* Checkpoint: rewrite done */
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack stage 4 rewrite");

	/* ------------------------------------------------------------
	 * Truncate the tail when the packed layout shrank, then finish
	 * the metapage.  RelationTruncate is safe here: the build
	 * transaction owns the index exclusively, and BuildIndex logs
	 * the final block range with log_newpage_range only after this
	 * returns.  RelationTruncate only handles the main fork, so an
	 * init-fork build (unlogged index) keeps orphan tail blocks;
	 * they are unreachable (no chain points at them) and only cost
	 * disk space.
	 * ------------------------------------------------------------ */
	INSTR_TIME_SET_CURRENT(stage_start);

	new_nblocks = n_start + (BlockNumber) n_pages;

	if (new_nblocks < old_nblocks)
	{
		if (forkNum == MAIN_FORKNUM)
			RelationTruncate(index, new_nblocks);
		else
			elog(INFO, "ATL repack: %u orphan tail blocks left in the %s "
				 "fork (RelationTruncate handles the main fork only)",
				 old_nblocks - new_nblocks, forkNames[forkNum]);
	}

	/* Metapage finish: same building-time discipline as
	 * HnswUpdateMetaPage's building branch (plain MarkBufferDirty,
	 * no GenericXLog -- BuildIndex's log_newpage_range covers WAL),
	 * done in one edit because the entry point, the two chain tails
	 * and the ATL status must land together */
	{
		Buffer		buf;
		Page		page;
		HnswMetaPage metap;
		uint64		newkey = entry_newkey;

		buf = ReadBufferExtended(index, forkNum, HNSW_METAPAGE_BLKNO,
								 RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		page = BufferGetPage(buf);
		metap = HnswPageGetMeta(page);

		metap->entryBlkno = AtlRepackKeyBlkno(newkey);
		metap->entryOffno = AtlRepackKeyOffno(newkey);
		/* entryLevel is unchanged: the tuple's content is preserved */
		metap->insertPage = e_start + (BlockNumber) (e_pages - 1);
		metap->neighborInsertPage = n_pages > 0
			? n_start + (BlockNumber) (n_pages - 1)
			: InvalidBlockNumber;
		/* Stage 4 complete: the packed layout is now the real layout */
		metap->atl_build_status = ATL_BUILD_COMPLETED;

		MarkBufferDirty(buf);
		UnlockReleaseBuffer(buf);
	}

	truncate_ms = AtlRepackElapsedMilliseconds(stage_start);

	/* ------------------------------------------------------------
	 * Verification (batch 2 D4): the checks ran inline in pass 2,
	 * page by page, while each page was still locked and filled in
	 * memory.  There is no separate re-read to time, so the timing
	 * line keeps verify=0.000 for log compatibility; the check cost
	 * is included in pass2_ms.
	 * ------------------------------------------------------------ */
	verify_ms = 0.0;
	elog(INFO, "ATL repack: rewrite verified (%llu neighbor pointers "
		 "checked, %d spot checks passed)",
		 (unsigned long long) vctx.ptr_checks, vctx.spots_passed);

	elog(INFO, "ATL repack timing: stage 4 mapping=%.3f ms, pass1=%.3f ms, "
		 "pass2=%.3f ms, truncate+meta=%.3f ms, verify=%.3f ms, "
		 "stage 4 total=%.3f ms",
		 mapping_ms, pass1_ms, pass2_ms, truncate_ms, verify_ms,
		 AtlRepackElapsedMilliseconds(total_start));
	elog(INFO, "ATL repack memory: peak pipeline context %llu MB "
		 "(stage 4 checkpoints included)",
		 (unsigned long long) (peak_mem >> 20));

	elog(NOTICE, "ATL repack complete (stages 1-4), old_blocks=%u new_blocks=%u",
		 old_nblocks, new_nblocks);
}

/* ----------------------------------------------------------------
 * AtlRepackRun -- stages 1-3 against the materialized index.
 * Returns true when stage 3 produced the packed write orders (and
 * fills *out_maps / *pack for stage 4); false when the pipeline
 * decided there is nothing to rewrite.
 * ---------------------------------------------------------------- */
static bool
AtlRepackRun(HnswBuildState *buildstate, AtlPhysicalMaps *out_maps,
			  AtlRepackPacking *pack)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlConfig	cfg;
	AtlPhysicalMaps maps;
	AtlAccumulator acc;
	AtlRepackTraceStats stats;
	AtlRepackConvergence conv;
	repacktidhash_hash *sample_tidhash;
	AtlPhysicalLoc *resolved = NULL;
	AtlPhysicalLoc *reservoir;
	AtlPhysicalLoc *queries;
	int			n_resolved = 0;
	int			n_reservoir = 0;
	uint64		elements_seen = 0;
	int			n_queries = 0;
	int			S;
	int			m = buildstate->m;
	uint64		peak_mem = 0;
	Size		map_bytes;
	instr_time	total_start;
	instr_time	stage_start;
	double		id_ms;
	double		trace_ms = 0.0;
	double		capacity_ms;
	double		e_extract_ms;
	double		n_extract_ms;
	double		e_pack_ms;
	double		n_pack_ms;
	double		e_refine_ms = 0.0;
	double		n_refine_ms = 0.0;
	bool		early_stop = false;

	AtlPopulateConfig(&cfg);

	elog(INFO, "ATL repack: running stages 1-3 on the materialized vanilla index");

	memset(&maps, 0, sizeof(maps));
	memset(&stats, 0, sizeof(stats));

	INSTR_TIME_SET_CURRENT(total_start);

	/* --------------------------------------------------------
	 * Stage 3 pre-requisite: physical-order ID assignment
	 * -------------------------------------------------------- */
	INSTR_TIME_SET_CURRENT(stage_start);

	/* Small hash of the sampled heap TIDs for in-scan resolution */
	sample_tidhash = repacktidhash_create(CurrentMemoryContext, 64, NULL);
	if (buildstate->repack_n_samples > 0)
	{
		for (int i = 0; i < buildstate->repack_n_samples; i++)
		{
			RepackTidEntry *te;
			bool		found;

			te = repacktidhash_insert(sample_tidhash,
									  buildstate->repack_samples[i], &found);
			if (!found)
				te->resolved = false;
		}
	}

	S = cfg.sample_queries;
	if (S <= 0)
		S = 1;					/* reservoir still needs a positive cap */
	reservoir = (AtlPhysicalLoc *) palloc((Size) S * sizeof(AtlPhysicalLoc));

	AtlAssignPhysicalIds(buildstate, &maps, sample_tidhash, &n_resolved,
						  reservoir, S, &n_reservoir, &elements_seen);

	/* Compact the resolved samples into a dense query array */
	if (n_resolved > 0)
	{
		repacktidhash_iterator it;
		RepackTidEntry *te;
		int			n_dense = 0;

		resolved = (AtlPhysicalLoc *)
			palloc((Size) n_resolved * sizeof(AtlPhysicalLoc));

		repacktidhash_start_iterate(sample_tidhash, &it);
		while ((te = repacktidhash_iterate(sample_tidhash, &it)) != NULL)
		{
			if (te->resolved)
				resolved[n_dense++] = te->loc;
		}

		n_resolved = n_dense;
	}

	map_bytes = ((Size) maps.n_elements + maps.n_neighbors)
		* (sizeof(AtlPhysicalLoc) + sizeof(uint16));

	id_ms = AtlRepackElapsedMilliseconds(stage_start);
	elog(INFO, "ATL repack: physical IDs assigned: E=%u N=%u tuples "
		 "on %u pages (E-pages=%u, N-pages=%u) in %.3f ms",
		 maps.n_elements, maps.n_neighbors, maps.n_pages,
		 maps.n_epages, maps.n_npages, id_ms);
	elog(INFO, "ATL repack: ID maps memory >= %.1f MB "
		 "(forward arrays only; reverse lookup via binary search)",
		 (double) map_bytes / (1024.0 * 1024.0));

	/* Checkpoint: after the ID maps */
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack physical ID maps");

	if (maps.n_elements == 0)
	{
		elog(INFO, "ATL repack: empty index, nothing to do");
		return false;
	}

	/* --------------------------------------------------------
	 * Query set: BuildCallback heaptid samples (serial builds) or
	 * the page-scan element reservoir (parallel builds)
	 * -------------------------------------------------------- */
	S = cfg.sample_queries;
	if (S <= 0)
	{
		elog(INFO, "ATL repack: sample_queries=%d, skipping trace collection", S);
		return false;
	}
	if (S > (int) maps.n_elements)
	{
		elog(NOTICE, "ATL repack: sample_queries=%d > n_elements=%u, using n_elements",
			 S, maps.n_elements);
		S = (int) maps.n_elements;
	}

	if (n_resolved > 0)
	{
		queries = resolved;
		n_queries = Min(S, n_resolved);
		elog(INFO, "ATL repack: %d / %d heap scan samples resolved to element "
			 "locations, tracing %d",
			 n_resolved, buildstate->repack_n_samples, n_queries);
		if (n_resolved < buildstate->repack_n_samples)
			elog(NOTICE, "ATL repack: %d sampled heap TIDs not found in the index",
				 buildstate->repack_n_samples - n_resolved);
	}
	else
	{
		queries = reservoir;
		n_queries = Min(S, n_reservoir);
		elog(NOTICE, "ATL repack: no heap scan samples available "
			 "(parallel build), using the %d-element page-scan reservoir",
			 n_queries);
	}

	/* --------------------------------------------------------
	 * Bounded counters
	 * -------------------------------------------------------- */
	AtlInitAccumulatorCounters(&acc, &cfg, (int) maps.n_elements,
								(int) maps.n_neighbors);
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack bounded counters");

	/* m must match the stored index (metapage), not just buildstate */
	HnswGetMetaPageInfo(index, &m, NULL);

	/* --------------------------------------------------------
	 * Stage 2: trace collection on disk
	 * -------------------------------------------------------- */
	AtlRepackConvInit(&conv, &acc, &cfg);
	{
		MemoryContext qctx = AllocSetContextCreate(buildstate->repack_context,
												   "ATL repack query context",
												   ALLOCSET_DEFAULT_SIZES);
		int			ef_search = (cfg.ef_search > 0) ? cfg.ef_search : 64;

		INSTR_TIME_SET_CURRENT(stage_start);

		for (int i = 0; i < n_queries; i++)
		{
			MemoryContext oldCtx = MemoryContextSwitchTo(qctx);

			AtlRepackTraceQuery(index, forkNum, &queries[i],
								 &buildstate->support, m, ef_search,
								 &maps, &acc, &stats);

			MemoryContextSwitchTo(oldCtx);
			MemoryContextReset(qctx);

			acc.n_completed++;
			stats.queries++;

			CHECK_FOR_INTERRUPTS();

			/* Optimization 2: periodic convergence + budget check */
			if ((i + 1) % ATL_REPACK_CONV_INTERVAL == 0)
			{
				AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
											 &peak_mem, "repack trace accumulation");

				if (AtlRepackCheckConvergence(&conv, &acc))
				{
					early_stop = true;
					elog(INFO, "ATL repack: early stop after %d queries "
						 "(top-K Jaccard %.4f >= %.2f for %d consecutive checks)",
						 stats.queries, conv.last_avg,
						 ATL_REPACK_CONV_JACCARD, conv.streak);
					break;
				}
			}
		}

		MemoryContextDelete(qctx);
	}

	trace_ms = AtlRepackElapsedMilliseconds(stage_start);
	elog(INFO, "ATL repack: traced %d / %d sample queries in %.3f ms%s; "
		 "avg accesses per query: element=%.1f neighbor=%.1f",
		 stats.queries, n_queries, trace_ms,
		 early_stop ? " (early stop)" : "",
		 stats.queries > 0
		 ? (double) stats.element_accesses / stats.queries : 0.0,
		 stats.queries > 0
		 ? (double) stats.neighbor_accesses / stats.queries : 0.0);

	AtlLogCountersStats("element", &acc.element_counters);
	AtlLogCountersStats("neighbor", &acc.neighbor_counters);

	AtlRepackConvDestroy(&conv);

	if (acc.n_completed == 0)
	{
		elog(WARNING, "ATL repack: no traces collected, skipping packing");
		AtlFreeAccumulator(&acc);
		return false;
	}

	/*
	 * D9: trace collection is over, so pack the sparse per-row blocks
	 * into the compact CSR that packing/refinement consume.  This is
	 * the only point where the counters change shape; from here on the
	 * consumers see exactly the dense layout's non-empty slots per row,
	 * in slot order.
	 */
	{
		instr_time	finalize_start;

		INSTR_TIME_SET_CURRENT(finalize_start);
		AtlFinalizeAccumulator(&acc);
		elog(INFO, "ATL repack: counters finalized in %.3f ms",
			 AtlRepackElapsedMilliseconds(finalize_start));
		AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
									 &peak_mem, "repack counter CSR");
	}

	/* --------------------------------------------------------
	 * Stage 3: capacities + affinity packing
	 * -------------------------------------------------------- */
	INSTR_TIME_SET_CURRENT(stage_start);
	{
		int			K_E;
		int			K_N;

		/*
		 * Page capacities from the ID scan's byte statistics — the
		 * same floor(BLCKSZ / avg_size) formula as
		 * AtlComputePageCapacity, computed from the tuples actually
		 * stored on disk (the in-memory graph is already released at
		 * this point of the build).
		 */
		K_E = maps.n_elements > 0
			? (int) ((double) BLCKSZ * (double) maps.n_elements
					 / (double) maps.element_bytes)
			: 1;
		K_N = maps.n_neighbors > 0
			? (int) ((double) BLCKSZ * (double) maps.n_neighbors
					 / (double) maps.neighbor_bytes)
			: 1;

		if (K_E < 1)
			K_E = 1;
		if (K_N < 1)
			K_N = 1;

		pack->K_E = K_E;
		pack->K_N = K_N;

		capacity_ms = AtlRepackElapsedMilliseconds(stage_start);
		elog(INFO, "ATL repack: page capacities K_E=%d (%.0f B/tuple), "
			 "K_N=%d (%.0f B/tuple) in %.3f ms",
			 K_E, maps.n_elements > 0
			 ? (double) maps.element_bytes / maps.n_elements : 0.0,
			 K_N, maps.n_neighbors > 0
			 ? (double) maps.neighbor_bytes / maps.n_neighbors : 0.0,
			 capacity_ms);

		/* ---- ElementTuple sub-pipeline ----
		 *
		 * Dematerialized: packing and refinement extract each
		 * tuple row's top-K straight from the bounded counters
		 * (*FromCounters entry points); the N×K affinity matrix is
		 * never built, so stage 3's resident set stays at the
		 * counters plus the packing output. */
		{
			int		   *P_E;
			AtlPage  **pages_E;
			AtlPackArena *arena_E;
			AtlPackingTail tail_E;
			int			n_epages;
			uint32		n_nonempty;

			INSTR_TIME_SET_CURRENT(stage_start);
			n_nonempty = AtlRepackCountNonEmptyRows(&acc.element_counters);
			e_extract_ms = AtlRepackElapsedMilliseconds(stage_start);
			elog(INFO, "ATL repack: top-K extracted on demand from element "
				 "counters (n_tuples=%u, K=%d, non_empty_rows=%u) "
				 "in %.3f ms",
				 acc.element_counters.n_rows, cfg.top_affinity, n_nonempty,
				 e_extract_ms);

			INSTR_TIME_SET_CURRENT(stage_start);
			AtlGreedyPackingFromCounters(&acc.element_counters,
										  cfg.top_affinity, K_E,
										  cfg.seed_softmax, &P_E, &pages_E,
										  &n_epages, &arena_E, &tail_E);
			e_pack_ms = AtlRepackElapsedMilliseconds(stage_start);
			elog(INFO, "ATL repack timing: ElementTuple greedy packing: %.3f ms",
				 e_pack_ms);

			if (cfg.refine_iterations > 0)
			{
				INSTR_TIME_SET_CURRENT(stage_start);
				AtlIterativeRefinementFromCounters(&acc.element_counters,
													cfg.top_affinity, P_E,
													pages_E, &tail_E,
													(int) maps.n_elements,
													cfg.refine_iterations, K_E);
				e_refine_ms = AtlRepackElapsedMilliseconds(stage_start);
				elog(INFO, "ATL repack timing: ElementTuple refinement: %.3f ms",
					 e_refine_ms);
			}

			elog(INFO, "ATL repack: ElementTuple packing: E-pages=%d",
				 n_epages);

			/* Keep the packed write order for stage 4 */
			AtlRepackFlattenOrder(pages_E, &tail_E, P_E, maps.n_elements,
								   "ElementTuple", &pack->e_order);
			AtlFreePacking(pages_E, P_E, arena_E, &tail_E);
		}

		/* ---- NeighborTuple sub-pipeline (dematerialized, see above) ---- */
		{
			int		   *P_N;
			AtlPage  **pages_N;
			AtlPackArena *arena_N;
			AtlPackingTail tail_N;
			int			n_npages;
			uint32		n_nonempty;

			INSTR_TIME_SET_CURRENT(stage_start);
			n_nonempty = AtlRepackCountNonEmptyRows(&acc.neighbor_counters);
			n_extract_ms = AtlRepackElapsedMilliseconds(stage_start);
			elog(INFO, "ATL repack: top-K extracted on demand from neighbor "
				 "counters (n_tuples=%u, K=%d, non_empty_rows=%u) "
				 "in %.3f ms",
				 acc.neighbor_counters.n_rows, cfg.top_affinity, n_nonempty,
				 n_extract_ms);

			INSTR_TIME_SET_CURRENT(stage_start);
			AtlGreedyPackingFromCounters(&acc.neighbor_counters,
										  cfg.top_affinity, K_N,
										  cfg.seed_softmax, &P_N, &pages_N,
										  &n_npages, &arena_N, &tail_N);
			n_pack_ms = AtlRepackElapsedMilliseconds(stage_start);
			elog(INFO, "ATL repack timing: NeighborTuple greedy packing: %.3f ms",
				 n_pack_ms);

			if (cfg.refine_iterations > 0)
			{
				INSTR_TIME_SET_CURRENT(stage_start);
				AtlIterativeRefinementFromCounters(&acc.neighbor_counters,
													cfg.top_affinity, P_N,
													pages_N, &tail_N,
													(int) maps.n_neighbors,
													cfg.refine_iterations, K_N);
				n_refine_ms = AtlRepackElapsedMilliseconds(stage_start);
				elog(INFO, "ATL repack timing: NeighborTuple refinement: %.3f ms",
					 n_refine_ms);
			}

			elog(INFO, "ATL repack: NeighborTuple packing: N-pages=%d",
				 n_npages);

			/* Keep the packed write order for stage 4 */
			AtlRepackFlattenOrder(pages_N, &tail_N, P_N, maps.n_neighbors,
								   "NeighborTuple", &pack->n_order);
			AtlFreePacking(pages_N, P_N, arena_N, &tail_N);
		}
	}

	/* Checkpoint: after packing */
	AtlCheckContextMemoryBudget(buildstate->repack_context, &cfg,
								 &peak_mem, "repack packing");

	AtlFreeAccumulator(&acc);

	elog(INFO, "ATL repack timing summary: ID assignment=%.3f ms, "
		 "trace=%.3f ms (early stop: %s), capacity=%.3f ms, "
		 "extract=%.3f ms, packing=%.3f ms, refinement=%.3f ms, total=%.3f ms",
		 id_ms, trace_ms, early_stop ? "yes" : "no", capacity_ms,
		 e_extract_ms + n_extract_ms, e_pack_ms + n_pack_ms,
		 e_refine_ms + n_refine_ms,
		 AtlRepackElapsedMilliseconds(total_start));
	elog(INFO, "ATL repack memory: peak pipeline context %llu MB (stages 1-3)",
		 (unsigned long long) (peak_mem >> 20));

	/* Hand the physical maps and the packed write orders to stage 4.
	 * All arrays were allocated in the repack context, which stays
	 * alive until AtlRepackMain finishes. */
	*out_maps = maps;
	pack->valid = true;
	return true;
}

/* Release the BuildCallback sample reservoir (buildstate memory,
 * not the repack context) */
static void
AtlRepackFreeSamples(HnswBuildState *buildstate)
{
	if (buildstate->repack_samples != NULL)
	{
		pfree(buildstate->repack_samples);
		buildstate->repack_samples = NULL;
		buildstate->repack_n_samples = 0;
		buildstate->repack_samples_seen = 0;
	}
}

/* ----------------------------------------------------------------
 * AtlRepackMain -- entry point from BuildIndex
 *
 * Runs after BuildGraph(): the vanilla index is fully materialized
 * (in-memory phase flushed and/or on-disk inserts complete), so
 * stages 1-3 only read it.  Any stage 1-3 failure leaves the
 * vanilla index intact; it is caught here and reported as a
 * WARNING (downgrade, not abort -- the index stays complete and
 * usable, just not optimized).
 *
 * Stage 4 is deliberately OUTSIDE the PG_TRY: once its pass 2
 * starts overwriting pages in place, the vanilla layout no longer
 * exists as a fallback, and a half-rewritten index would carry old
 * pointers into relocated pages.  There is no safe way to continue
 * from that state, so any stage 4 ERROR must propagate and abort
 * the whole CREATE INDEX; the transaction abort discards the
 * half-built index, which is the only crash-safe outcome.  (The
 * same reasoning applies to a backend crash between pass 2 pages:
 * replay/redo of an unlogged-so-far build index never sees a
 * partially repacked relation because log_newpage_range only runs
 * after stage 4 returns.)
 * ---------------------------------------------------------------- */
void
AtlRepackMain(HnswBuildState *buildstate)
{
	MemoryContext repack_ctx;
	MemoryContext oldCtx;
	AtlPhysicalMaps maps;
	AtlRepackPacking pack;
	bool		packed;

	if (!atl_repack)
		return;

	repack_ctx = AllocSetContextCreate(CurrentMemoryContext,
									   "ATL repack context",
									   ALLOCSET_DEFAULT_SIZES);
	buildstate->repack_context = repack_ctx;

	oldCtx = MemoryContextSwitchTo(repack_ctx);

	memset(&maps, 0, sizeof(maps));
	AtlRepackInitPacking(&pack);

	/* ---- Stages 1-3: read-only, catch-and-continue ---- */
	PG_TRY();
	{
		packed = AtlRepackRun(buildstate, &maps, &pack);
	}
	PG_CATCH();
	{
		ErrorData  *errdata;

		MemoryContextSwitchTo(oldCtx);
		errdata = CopyErrorData();
		FlushErrorState();

		MemoryContextDelete(repack_ctx);
		buildstate->repack_context = NULL;
		AtlRepackFreeSamples(buildstate);

		ereport(WARNING,
				(errmsg("ATL repack stages 1-3 aborted; index keeps vanilla layout"),
				 errdetail("%s", errdata->message ? errdata->message
							: "unknown error")));
		FreeErrorData(errdata);
		return;
	}
	PG_END_TRY();

	if (!packed)
	{
		/* Stages 1-3 decided there is nothing to rewrite (reason
		 * already logged); the index keeps its vanilla layout */
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(repack_ctx);
		buildstate->repack_context = NULL;
		AtlRepackFreeSamples(buildstate);
		return;
	}

	/* ---- Stage 4: in-place rewrite, no catch-and-continue ---- */
	AtlRewritePackedLayout(buildstate, &maps, &pack);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(repack_ctx);
	buildstate->repack_context = NULL;
	AtlRepackFreeSamples(buildstate);
}
