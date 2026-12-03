/* ----------------------------------------------------------------
 * hnswatl.c -- ATL post-build repack on the original single-chain
 * pgvector 0.8.0 HNSW layout
 *
 * See hnswatl.h for the stage overview and error semantics.  This
 * implementation deliberately does NOT depend on SEN: ElementTuples
 * and NeighborTuples stay on one page chain, pages are filled by byte
 * capacity, and a page may mix both tuple types.
 *
 * Memory model (hnsw.atl_max_memory, auto = maintenance_work_mem/2):
 *   - stage 1 maps:        loc(8) + len(2) + type(1) bytes / tuple, plus
 *                          4 bytes / page for the O(1) location lookup
 *   - stage 2 counters:    M slots * 8 bytes / tuple (one unified set;
 *                          M is reduced automatically when needed)
 *   - stage 3 packing:     ~24 bytes / tuple of transient workspace
 *   - stage 4:             new location (8 bytes/tuple) + page arrays
 * Every checkpoint uses AtlCheckBudget(); a breach raises ERROR, which
 * AtlRepackMain catches during stages 1-3 and turns into a WARNING
 * ("falling back to default layout").  Stage 4 is not caught: it
 * overwrites the vanilla pages in place.
 * ---------------------------------------------------------------- */

#include "postgres.h"

#include <float.h>
#include <math.h>

#include "access/parallel.h"
#include "catalog/storage.h"
#include "hnsw.h"
#include "hnswatl.h"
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

/* ----------------------------------------------------------------
 * GUCs (registered in hnsw.c / HnswInit)
 * ---------------------------------------------------------------- */
bool		atl_repack = false;
bool		atl_enable = false;
int			atl_sample_queries = 200;
int			atl_ef_search = 64;
int			atl_window = 100;
int			atl_top_affinity = 20;
int			atl_refine_iterations = 5;
double		atl_decay_lambda = 0.0;
int			atl_seed_softmax = 10;
int			atl_max_memory = 0;
int			atl_affinity_slots = 0;
int			atl_affinity_slots_neighbor = 0;	/* accepted, unused */
bool		atl_locality_score_enabled = false;

#define ATL_EMPTY_SLOT		UINT32_MAX

/* Convergence early-stop parameters (same as the GPO repack) */
#define ATL_CONV_INTERVAL	50
#define ATL_CONV_ROWS		1000
#define ATL_CONV_JACCARD	0.95
#define ATL_CONV_STREAK		2

#define ATL_TRACE_INIT		4096

/* ----------------------------------------------------------------
 * Configuration / memory budget
 * ---------------------------------------------------------------- */

typedef struct AtlConfig
{
	bool		enabled;
	int			sample_queries;
	int			ef_search;
	int			window;
	int			top_affinity;
	int			refine_iterations;
	double		decay_lambda;
	int			seed_softmax;
	int			max_memory_mb;
	int			affinity_slots;
}			AtlConfig;

static bool
AtlEnabled(void)
{
	return atl_repack || atl_enable;
}

static void
AtlPopulateConfig(AtlConfig *cfg)
{
	cfg->enabled = AtlEnabled();
	cfg->sample_queries = atl_sample_queries;
	cfg->ef_search = atl_ef_search;
	cfg->window = atl_window;
	cfg->top_affinity = atl_top_affinity;
	cfg->refine_iterations = atl_refine_iterations;
	cfg->decay_lambda = atl_decay_lambda;
	cfg->seed_softmax = atl_seed_softmax;
	cfg->max_memory_mb = atl_max_memory;
	cfg->affinity_slots = atl_affinity_slots;
}

static Size
AtlMemoryBudget(const AtlConfig *cfg)
{
	if (cfg->max_memory_mb > 0)
		return (Size) cfg->max_memory_mb * 1024 * 1024;

	return (Size) maintenance_work_mem * 1024L / 2;
}

static void
AtlCheckBudget(MemoryContext ctx, const AtlConfig *cfg, Size *peak_mem,
			   const char *stage)
{
	Size		used = MemoryContextMemAllocated(ctx, true);
	Size		budget = AtlMemoryBudget(cfg);

	if (used > *peak_mem)
		*peak_mem = used;

	if (used > budget)
		ereport(ERROR,
				(errcode(ERRCODE_OUT_OF_MEMORY),
				 errmsg("ATL repack memory (%zu MB) exceeded hnsw.atl_max_memory budget (%zu MB) at %s",
						used / (1024 * 1024), budget / (1024 * 1024), stage),
				 errhint("Increase hnsw.atl_max_memory, or increase maintenance_work_mem (auto budget is half of it).")));
}

static double
AtlElapsedMs(instr_time start)
{
	instr_time	end;

	INSTR_TIME_SET_CURRENT(end);
	INSTR_TIME_SUBTRACT(end, start);
	return INSTR_TIME_GET_MILLISEC(end);
}

/* ----------------------------------------------------------------
 * BuildCallback sampling hook
 * ---------------------------------------------------------------- */

void
AtlRepackSampleHeaptid(HnswBuildState *buildstate, ItemPointer heaptid)
{
	if (!AtlEnabled())
		return;

	if (buildstate->atl_samples == NULL)
	{
		buildstate->atl_sample_cap = Max(atl_sample_queries, 1);
		/* TopTransactionContext survives the per-tuple resets of the
		 * index build scan; the array is released in FreeBuildState. */
		buildstate->atl_samples =
			(ItemPointerData *) MemoryContextAlloc(TopTransactionContext,
												   (Size) buildstate->atl_sample_cap
												   * sizeof(ItemPointerData));
		buildstate->atl_n_samples = 0;
		buildstate->atl_samples_seen = 0;
	}

	buildstate->atl_samples_seen++;

	if (buildstate->atl_n_samples < buildstate->atl_sample_cap)
		buildstate->atl_samples[buildstate->atl_n_samples++] = *heaptid;
	else
	{
		uint64		j = (uint64) (RandomDouble()
								  * (double) buildstate->atl_samples_seen);

		if (j < (uint64) buildstate->atl_sample_cap)
			buildstate->atl_samples[j] = *heaptid;
	}
}

void
AtlRepackFreeSamples(HnswBuildState *buildstate)
{
	if (buildstate->atl_samples != NULL)
	{
		pfree(buildstate->atl_samples);
		buildstate->atl_samples = NULL;
		buildstate->atl_sample_cap = 0;
		buildstate->atl_n_samples = 0;
		buildstate->atl_samples_seen = 0;
	}
}

/* ----------------------------------------------------------------
 * Physical maps (unified ID space, IDs in (blkno, offno) order)
 * ---------------------------------------------------------------- */

typedef struct AtlTupleRef
{
	BlockNumber blkno;
	OffsetNumber offno;
}			AtlTupleRef;

typedef struct AtlMaps
{
	uint32		n_tuples;
	uint32		n_elements;
	uint32		n_neighbors;
	AtlTupleRef *loc;			/* id -> old location, in (blkno, offno) order */
	uint16	   *len;			/* id -> MAXALIGNed tuple length */
	uint8	   *type;			/* id -> HNSW_ELEMENT/NEIGHBOR_TUPLE_TYPE */
	uint32	   *page_base;		/* first ID of every data page + sentinel */
	BlockNumber n_blocks;		/* relation size when the pages were scanned */
	size_t		element_bytes;
	size_t		neighbor_bytes;
	uint32		n_pages;		/* data pages scanned */
}			AtlMaps;

/*
 * Per-tuple arrays outgrow palloc's 1 GB limit at 100M tuples (loc[]
 * alone is 1.6 GB), so large arrays use the huge allocation API.
 * pfree releases both kinds.
 */
static void *
AtlAllocArray(Size nmemb, Size size)
{
	Size		bytes = mul_size(nmemb, size);

	if (bytes > MaxAllocSize)
		return MemoryContextAllocHuge(CurrentMemoryContext, bytes);
	return palloc(bytes);
}

static void *
AtlReallocArray(void *ptr, Size nmemb, Size size)
{
	Size		bytes = mul_size(nmemb, size);

	if (bytes > MaxAllocSize)
		return repalloc_huge(ptr, bytes);
	return repalloc(ptr, bytes);
}

/* Sample TID -> resolved tuple ID */
typedef struct AtlSampleEntry
{
	ItemPointerData tid;
	uint32		id;
	bool		resolved;
	char		status;
}			AtlSampleEntry;

static inline uint32
AtlHashTid(ItemPointerData tid)
{
	uint64		key = ((uint64) ItemPointerGetBlockNumber(&tid) << 32) |
		(uint64) ItemPointerGetOffsetNumber(&tid);

	key ^= key >> 33;
	key *= UINT64CONST(0xff51afd7ed558ccd);
	key ^= key >> 33;
	key *= UINT64CONST(0xc4ceb9fe1a85ec53);
	key ^= key >> 33;
	return (uint32) key;
}

#define SH_PREFIX atl_tidhash
#define SH_ELEMENT_TYPE AtlSampleEntry
#define SH_KEY_TYPE ItemPointerData
#define SH_KEY tid
#define SH_HASH_KEY(tb, key) AtlHashTid(key)
#define SH_EQUAL(tb, a, b) ItemPointerEquals(&(a), &(b))
#define SH_SCOPE extern
#define SH_DECLARE
#include "lib/simplehash.h"

#define SH_PREFIX atl_tidhash
#define SH_ELEMENT_TYPE AtlSampleEntry
#define SH_KEY_TYPE ItemPointerData
#define SH_KEY tid
#define SH_HASH_KEY(tb, key) AtlHashTid(key)
#define SH_EQUAL(tb, a, b) ItemPointerEquals(&(a), &(b))
#define SH_SCOPE extern
#define SH_DEFINE
#include "lib/simplehash.h"

/*
 * Resolve an old (blkno, offno) to its unified tuple ID.  IDs were
 * handed out in ascending (blkno, offno) scan order and every line
 * pointer of the scanned pages is in use, so the ID is the page's
 * first ID plus the offset.  page_base[blkno + 1] bounds the check.
 */
static uint32
AtlLocate(const AtlMaps *maps, BlockNumber blkno, OffsetNumber offno,
		  uint8 expected_type, const char *what)
{
	uint32		id;

	if (blkno < HNSW_HEAD_BLKNO || blkno >= maps->n_blocks ||
		offno < FirstOffsetNumber)
		elog(ERROR, "ATL repack: %s pointer (%u,%u) is out of range",
			 what, blkno, offno);

	id = maps->page_base[blkno] + (uint32) (offno - FirstOffsetNumber);
	if (id >= maps->page_base[blkno + 1])
		elog(ERROR, "ATL repack: %s pointer (%u,%u) has no tuple in the physical map",
			 what, blkno, offno);

	if (expected_type != 0 && maps->type[id] != expected_type)
		elog(ERROR, "ATL repack: %s location (%u,%u) is not the expected tuple type",
			 what, blkno, offno);

	return id;
}

static void
AtlMapsGrow(AtlMaps *maps, uint32 new_capacity)
{
	maps->loc = (AtlTupleRef *) AtlReallocArray(maps->loc, new_capacity,
												sizeof(AtlTupleRef));
	maps->len = (uint16 *) AtlReallocArray(maps->len, new_capacity,
										   sizeof(uint16));
	maps->type = (uint8 *) AtlReallocArray(maps->type, new_capacity,
										   sizeof(uint8));
}

/*
 * Stage 1: one sequential scan over the data pages.  Assigns a stable
 * unified ID to every tuple, records its length/type/location and the
 * first ID of every page, and resolves the BuildCallback heap-TID
 * samples to element IDs.  Also keeps an element-ID reservoir as the
 * query set for parallel builds.
 *
 * The scan requires every line pointer of every data page to be in
 * use: AtlLocate() maps (blkno, offno) to an ID arithmetically.  An
 * index built by CREATE INDEX always satisfies this.
 */
static void
AtlAssignPhysicalIds(HnswBuildState *buildstate, AtlMaps *maps,
					 atl_tidhash_hash * sample_hash,
					 int *n_resolved, uint32 *reservoir, int reservoir_cap,
					 int *n_reservoir, uint64 *elements_seen)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	BlockNumber	nblocks = RelationGetNumberOfBlocksInFork(index, forkNum);
	/* upper bound on the tuples one page can hold (smallest HNSW tuple
	 * is a level-0 NeighborTuple of 36 bytes with its line pointer) */
	uint32		max_per_page = (uint32) (BLCKSZ - MAXALIGN(SizeOfPageHeaderData) -
										MAXALIGN(sizeof(HnswPageOpaqueData))) / 32;
	uint32		capacity = 4096;

	maps->loc = (AtlTupleRef *) AtlAllocArray(capacity, sizeof(AtlTupleRef));
	maps->len = (uint16 *) AtlAllocArray(capacity, sizeof(uint16));
	maps->type = (uint8 *) AtlAllocArray(capacity, sizeof(uint8));
	maps->page_base = (uint32 *) AtlAllocArray((Size) nblocks + 1, sizeof(uint32));
	maps->n_blocks = nblocks;

	for (BlockNumber blkno = HNSW_HEAD_BLKNO; blkno < nblocks; blkno++)
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoffno;

		/*
		 * Grow the maps before the page is locked: an out-of-memory
		 * ERROR under the lock would leak it when stages 1-3 are caught
		 * by AtlRepackMain().
		 */
		if (maps->n_tuples + max_per_page > capacity)
		{
			while (maps->n_tuples + max_per_page > capacity)
				capacity *= 2;
			AtlMapsGrow(maps, capacity);
		}

		buf = ReadBufferExtended(index, forkNum, blkno, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);
		maps->page_base[blkno] = maps->n_tuples;

		for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno++)
		{
			ItemId		iid = PageGetItemId(page, offno);
			Pointer		tup;
			Size		tuplen;
			uint32		id;
			uint8		type;

			if (!ItemIdIsNormal(iid))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: line pointer %u of page %u in index \"%s\" is not in use",
					 offno, blkno, RelationGetRelationName(index));
			}

			tup = (Pointer) PageGetItem(page, iid);
			tuplen = ItemIdGetLength(iid);
			type = *((uint8 *) tup);

			if (type != HNSW_ELEMENT_TUPLE_TYPE &&
				type != HNSW_NEIGHBOR_TUPLE_TYPE)
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: unrecognized tuple type %u at (%u,%u) in index \"%s\"",
					 type, blkno, offno, RelationGetRelationName(index));
			}

			id = maps->n_tuples++;
			maps->loc[id].blkno = blkno;
			maps->loc[id].offno = offno;
			maps->len[id] = (uint16) tuplen;
			maps->type[id] = type;

			if (type == HNSW_ELEMENT_TUPLE_TYPE)
			{
				HnswElementTuple etup = (HnswElementTuple) tup;

				maps->n_elements++;
				maps->element_bytes += tuplen;

				/* Resolve sampled heap TIDs carried by this element */
				for (int i = 0; i < HNSW_HEAPTIDS; i++)
				{
					AtlSampleEntry *se;

					if (!ItemPointerIsValid(&etup->heaptids[i]))
						break;
					se = atl_tidhash_lookup(sample_hash, etup->heaptids[i]);
					if (se != NULL && !se->resolved)
					{
						se->id = id;
						se->resolved = true;
						(*n_resolved)++;
					}
				}

				/* Reservoir over element IDs (parallel-build fallback) */
				(*elements_seen)++;
				if (*n_reservoir < reservoir_cap)
					reservoir[(*n_reservoir)++] = id;
				else
				{
					uint64		j = (uint64) (RandomDouble()
											  * (double) *elements_seen);

					if (j < (uint64) reservoir_cap)
						reservoir[j] = id;
				}
			}
			else
			{
				maps->n_neighbors++;
				maps->neighbor_bytes += tuplen;
			}
		}

		UnlockReleaseBuffer(buf);
		maps->n_pages++;
		CHECK_FOR_INTERRUPTS();
	}

	/* sentinel behind the last page, for AtlLocate's range check */
	maps->page_base[nblocks] = maps->n_tuples;
}

/* ----------------------------------------------------------------
 * Trace entries and bounded Space-Saving counters
 * ---------------------------------------------------------------- */

typedef struct AtlTraceEntry
{
	uint32		tuple_id;
	uint8		type;
	uint8		layer;
	uint16		padding;
}			AtlTraceEntry;

typedef struct AtlQueryTrace
{
	int			nentries;
	int			max_entries;
	AtlTraceEntry *entries;
}			AtlQueryTrace;

typedef struct AtlSlot
{
	uint32		partner;		/* ATL_EMPTY_SLOT when unused */
	float		weight;
}			AtlSlot;

/*
 * Trace-phase sparse row table (batch 3 D9 of the GPO repack).
 *
 * The 400 sample queries touch a bounded set of tuples, so a dense
 * n_rows x M array is mostly empty (0.37% non-empty rows at 100M
 * tuples, i.e. 44.8 GB of mostly unused slots).  During the trace a
 * row hash whose entries own one M-slot block each replaces it.  A
 * block starts all-empty exactly like a dense row, so the Space-Saving
 * semantics -- which slot a free partner lands in and the "first
 * minimum slot" eviction choice -- are unchanged.
 */
typedef struct AtlRowBlock
{
	uint32		row;			/* row ID (hash key) */
	AtlSlot    *slots;			/* M slots of this row */
	char		status;			/* simplehash bucket status */
}			AtlRowBlock;

static inline uint32
AtlHashRow(uint32 row)
{
	uint32		h = row * 2654435761u;

	return h ^ (h >> 16);
}

#define SH_PREFIX atl_rowhash
#define SH_ELEMENT_TYPE AtlRowBlock
#define SH_KEY_TYPE uint32
#define SH_KEY row
#define SH_HASH_KEY(tb, key) AtlHashRow(key)
#define SH_EQUAL(tb, a, b) ((a) == (b))
#define SH_SCOPE static inline
#define SH_DECLARE
#include "lib/simplehash.h"

#define SH_PREFIX atl_rowhash
#define SH_ELEMENT_TYPE AtlRowBlock
#define SH_KEY_TYPE uint32
#define SH_KEY row
#define SH_HASH_KEY(tb, key) AtlHashRow(key)
#define SH_EQUAL(tb, a, b) ((a) == (b))
#define SH_SCOPE static inline
#define SH_DEFINE
#include "lib/simplehash.h"

/*
 * Direct-mapped cache in front of the row hash: offers arrive in
 * bursts for the same row (every window partner of one trace entry is
 * offered twice), so a hit skips the hash probe.  The cached block
 * pointer is stable for the counter's lifetime.
 */
#define ATL_ROW_CACHE_SIZE 1024

typedef struct AtlRowCacheEntry
{
	uint32		row_plus1;		/* row ID + 1; 0 = empty */
	AtlSlot    *slots;
}			AtlRowCacheEntry;

typedef struct AtlCounters
{
	uint32		n_rows;
	int			m_slots;
	atl_rowhash_hash *rowhash;	/* trace phase: sparse row blocks */
	AtlRowCacheEntry *row_cache;
	MemoryContext context;		/* owns the row hash and the blocks */
	AtlSlot    *slots;			/* CSR after finalize: the non-empty
								 * slots of all rows, in row/slot order */
	int32	   *row_off;			/* CSR row offsets, n_rows + 1 entries */
	uint32		n_slots;		/* CSR slot count (nnz) */
	uint32		n_nonempty_rows;
	uint64		offers;
	uint64		evictions;
	uint64		used_slots;		/* non-empty slots */
	bool		finalized;		/* CSR built? */
}			AtlCounters;

typedef struct AtlAccumulator
{
	AtlCounters counters;
	uint32		n_tuples;
	int			n_completed;
	int			effective_window;
	float		effective_lambda;
}			AtlAccumulator;

/*
 * Initialize the bounded counter set: only the row hash is created
 * here; a row's M slots are allocated on its first offer, from `ctx`
 * (offers run with a short-lived per-query context current).
 */
static void
AtlInitCounters(AtlCounters *counters, MemoryContext ctx, uint32 n_rows,
				int m_slots)
{
	memset(counters, 0, sizeof(*counters));
	counters->n_rows = n_rows;
	counters->m_slots = m_slots;
	counters->context = ctx;
	counters->rowhash = atl_rowhash_create(ctx, 1024, NULL);
	counters->row_cache = (AtlRowCacheEntry *)
		MemoryContextAllocZero(ctx, ATL_ROW_CACHE_SIZE * sizeof(AtlRowCacheEntry));
}

/* Free every sparse row block, then the hash table itself. */
static void
AtlFreeSparseRows(AtlCounters *counters)
{
	if (counters->rowhash != NULL)
	{
		atl_rowhash_iterator it;
		AtlRowBlock *rb;

		atl_rowhash_start_iterate(counters->rowhash, &it);
		while ((rb = atl_rowhash_iterate(counters->rowhash, &it)) != NULL)
		{
			if (rb->slots != NULL)
				pfree(rb->slots);
			rb->slots = NULL;
		}

		atl_rowhash_destroy(counters->rowhash);
		counters->rowhash = NULL;
	}
}

/* Free the counter set (sparse rows or the finalized CSR). */
static void
AtlFreeCounters(AtlCounters *counters)
{
	AtlFreeSparseRows(counters);

	if (counters->slots != NULL)
	{
		pfree(counters->slots);
		counters->slots = NULL;
	}
	if (counters->row_off != NULL)
	{
		pfree(counters->row_off);
		counters->row_off = NULL;
	}
	if (counters->row_cache != NULL)
	{
		pfree(counters->row_cache);
		counters->row_cache = NULL;
	}

	counters->n_slots = 0;
	counters->n_nonempty_rows = 0;
	counters->finalized = false;
}

/*
 * Offer one (partner, weight) contribution to a tuple row's M bounded
 * slots (single linear probe):
 *   - partner already monitored  -> exact accumulation
 *   - not monitored, free slot   -> insert
 *   - not monitored, row full    -> Space-Saving eviction: the new
 *     partner replaces the minimum-weight slot and inherits its
 *     weight, so the retained weight only ever over-estimates.
 *
 * INVARIANT: a fresh block is memset to 0xFF (batch 1 D2), which makes
 * the weight of every empty slot a NaN.  No path may read an empty
 * slot's weight: AtlOffer() only reaches the eviction with a full row,
 * and every consumer tests partner != ATL_EMPTY_SLOT first.
 */
static void
AtlOffer(AtlCounters *counters, uint32 row, uint32 partner, float weight)
{
	AtlSlot    *slots;
	int			m = counters->m_slots;
	int			free_slot = -1;
	int			min_slot = 0;
	AtlRowCacheEntry *ce = &counters->row_cache[AtlHashRow(row) & (ATL_ROW_CACHE_SIZE - 1)];

	if (ce->row_plus1 == row + 1)
	{
		slots = ce->slots;
	}
	else
	{
		AtlRowBlock *rb;
		bool		found;

		rb = atl_rowhash_insert(counters->rowhash, row, &found);
		if (!found)
		{
			rb->slots = (AtlSlot *)
				MemoryContextAlloc(counters->context, (Size) m * sizeof(AtlSlot));
			memset(rb->slots, 0xFF, (Size) m * sizeof(AtlSlot));
		}
		slots = rb->slots;
		ce->row_plus1 = row + 1;
		ce->slots = slots;
	}

	counters->offers++;

	for (int s = 0; s < m; s++)
	{
		if (slots[s].partner == partner)
		{
			slots[s].weight += weight;
			return;
		}
		if (slots[s].partner == ATL_EMPTY_SLOT)
		{
			if (free_slot < 0)
				free_slot = s;
			continue;
		}
		if (slots[s].weight < slots[min_slot].weight)
			min_slot = s;
	}

	if (free_slot >= 0)
	{
		slots[free_slot].partner = partner;
		slots[free_slot].weight = weight;
		counters->used_slots++;
		return;
	}

	/* Space-Saving eviction; retained weight only over-estimates */
	slots[min_slot].weight += weight;
	slots[min_slot].partner = partner;
	counters->evictions++;
}

/*
 * Row access for consumers: slot order is preserved in both shapes
 * (the sparse M-slot block before finalize, the CSR range after).
 */
static void
AtlCountersGetRow(const AtlCounters *counters, uint32 row,
				  const AtlSlot **slots, int *n_slots)
{
	Assert(row < counters->n_rows);

	if (counters->finalized)
	{
		int32		start = counters->row_off[row];
		int			n = (int) (counters->row_off[row + 1] - start);

		*slots = n > 0 ? &counters->slots[start] : NULL;
		*n_slots = n;
	}
	else
	{
		AtlRowBlock *rb = atl_rowhash_lookup(counters->rowhash, row);

		if (rb == NULL)
		{
			*slots = NULL;
			*n_slots = 0;
		}
		else
		{
			*slots = rb->slots;
			*n_slots = counters->m_slots;
		}
	}
}

static int
AtlCompareRowBlockPtr(const void *a, const void *b)
{
	const AtlRowBlock *ra = *(AtlRowBlock *const *) a;
	const AtlRowBlock *rb = *(AtlRowBlock *const *) b;

	if (ra->row < rb->row)
		return -1;
	if (ra->row > rb->row)
		return 1;
	return 0;
}

/*
 * Fold the sparse trace-phase rows into the compact CSR consumed by
 * packing, refinement, the locality score and the assembly:
 *
 *   1. collect the row blocks and sort them by row ID (hash iteration
 *      order must never leak into the result);
 *   2. count the non-empty slots (nnz) and the non-empty rows;
 *   3. fill row_off[n_rows + 1] and copy each row's non-empty slots, in
 *      slot order, into slots[nnz].
 *
 * Every consumer therefore sees the same sequence of slots per row
 * that the former dense layout produced.
 */
static void
AtlFinalizeCounters(AtlCounters *counters)
{
	AtlRowBlock **blocks;
	uint32		nblocks;
	atl_rowhash_iterator it;
	AtlRowBlock *rb;
	Size		nnz = 0;
	uint32		n_nonempty = 0;
	uint32		pos;
	int32	   *row_off;
	AtlSlot    *csr;
	Size		off = 0;
	instr_time	start;

	if (counters->finalized)
		return;

	INSTR_TIME_SET_CURRENT(start);

	nblocks = counters->rowhash != NULL ? counters->rowhash->members : 0;
	blocks = (AtlRowBlock **)
		AtlAllocArray((Size) Max(nblocks, 1), sizeof(AtlRowBlock *));

	pos = 0;
	if (counters->rowhash != NULL)
	{
		atl_rowhash_start_iterate(counters->rowhash, &it);
		while ((rb = atl_rowhash_iterate(counters->rowhash, &it)) != NULL)
			blocks[pos++] = rb;
	}
	Assert(pos == nblocks);

	if (nblocks > 1)
		qsort(blocks, nblocks, sizeof(AtlRowBlock *), AtlCompareRowBlockPtr);

	/* Pass 1: nnz and non-empty row count */
	for (uint32 i = 0; i < nblocks; i++)
	{
		AtlSlot    *slots = blocks[i]->slots;
		uint32		cnt = 0;

		for (int s = 0; s < counters->m_slots; s++)
		{
			if (slots[s].partner != ATL_EMPTY_SLOT)
				cnt++;
		}
		nnz += cnt;
		if (cnt > 0)
			n_nonempty++;
	}

	/* int32 offsets: nnz is bounded by the tuple count times M */
	if (nnz > (Size) PG_INT32_MAX)
		elog(ERROR, "ATL repack: the counters need %zu slots, more than int32 offsets allow",
			 nnz);

	row_off = (int32 *) AtlAllocArray((Size) counters->n_rows + 1,
									   sizeof(int32));
	csr = nnz > 0 ? (AtlSlot *) AtlAllocArray(nnz, sizeof(AtlSlot)) : NULL;

	/* Pass 2: row_off + slot copy, both in row/slot order */
	pos = 0;
	for (uint32 r = 0; r < counters->n_rows; r++)
	{
		row_off[r] = (int32) off;

		if (pos < nblocks && blocks[pos]->row == r)
		{
			AtlSlot    *slots = blocks[pos]->slots;

			for (int s = 0; s < counters->m_slots; s++)
			{
				if (slots[s].partner != ATL_EMPTY_SLOT)
					csr[off++] = slots[s];
			}
			pos++;
		}
	}
	row_off[counters->n_rows] = (int32) off;
	Assert(off == nnz);
	Assert(pos == nblocks);

	pfree(blocks);

	/* the sparse blocks are no longer needed */
	AtlFreeSparseRows(counters);

	counters->slots = csr;
	counters->row_off = row_off;
	counters->n_slots = (uint32) nnz;
	counters->n_nonempty_rows = n_nonempty;
	counters->used_slots = nnz;
	counters->finalized = true;

	elog(INFO, "ATL repack: counters converted to CSR "
		 "(non_empty_rows=%u of %u, slots=%u, row_off=%.1f MB + slots=%.1f MB) "
		 "in %.3f ms",
		 n_nonempty, counters->n_rows, counters->n_slots,
		 (double) (((Size) counters->n_rows + 1) * sizeof(int32)) / (1024.0 * 1024.0),
		 (double) (nnz * sizeof(AtlSlot)) / (1024.0 * 1024.0),
		 AtlElapsedMs(start));
}

/*
 * Fold one query trace.  Unlike the SEN/GPO version there is only one
 * counter set, and pairs are formed across tuple types as well: an
 * ElementTuple and the NeighborTuple read right after it are exactly
 * the kind of pair ATL wants on the same page.
 */
static void
AtlFoldTrace(AtlAccumulator *acc, AtlQueryTrace *trace)
{
	int			n = trace->nentries;
	AtlTraceEntry *entries = trace->entries;
	uint32		n_tuples = acc->n_tuples;

	for (int i = 0; i < n; i++)
	{
		int			max_j = Min(i + acc->effective_window, n);
		uint32		ti = entries[i].tuple_id;

		if (ti >= n_tuples)
			elog(ERROR, "ATL repack: trace tuple id %u out of range", ti);

		for (int j = i + 1; j < max_j; j++)
		{
			uint32		tj = entries[j].tuple_id;
			float		decay;

			if (ti == tj)
				continue;
			if (tj >= n_tuples)
				elog(ERROR, "ATL repack: trace tuple id %u out of range", tj);

			decay = expf(-(float) (j - i) / acc->effective_lambda);
			AtlOffer(&acc->counters, ti, tj, decay);
			AtlOffer(&acc->counters, tj, ti, decay);
		}
	}
}

/*
 * Counter statistics after the trace: offers, evictions, the fill rate
 * over the n_rows x M slots a dense layout would have used, and how
 * much is actually allocated (the sparse row blocks).
 */
static void
AtlLogCounters(const AtlCounters *counters)
{
	Size		dense_slots = (Size) counters->n_rows * counters->m_slots;
	uint32		nblocks = counters->rowhash != NULL ? counters->rowhash->members : 0;
	Size		live_bytes = (Size) nblocks * counters->m_slots * sizeof(AtlSlot);

	elog(INFO, "ATL repack: unified counters: rows=%u M=%d offers=" UINT64_FORMAT
		 " evictions=" UINT64_FORMAT " fill=%.1f%%, %u rows allocated (%.1f MB of %.1f MB)",
		 counters->n_rows, counters->m_slots,
		 counters->offers, counters->evictions,
		 dense_slots > 0 ? 100.0 * (double) counters->used_slots / (double) dense_slots : 0.0,
		 nblocks, (double) live_bytes / (1024.0 * 1024.0),
		 (double) dense_slots * sizeof(AtlSlot) / (1024.0 * 1024.0));
}

/*
 * Choose M (slots per row).  An explicit hnsw.atl_affinity_slots is
 * honored as-is; 0 resolves to ceil(1.6 * K), the measured optimum of
 * the GPO repack, clamped to [8, 1024].  The counter rows are sparse,
 * so M is not lowered for the budget any more: the budget is enforced
 * on the actual usage at the checkpoints.  The fixed per-tuple maps
 * must still fit 3/4 of the budget, otherwise the repack gives up
 * here and the vanilla layout is kept.
 */
static int
AtlChooseSlots(const AtlConfig *cfg, uint32 n_rows, Size *budget_out)
{
	Size		budget = AtlMemoryBudget(cfg);
	Size		available = budget - budget / 4;
	uint32		top_affinity = cfg->top_affinity > 0 ? cfg->top_affinity : 20;
	int			m_auto = Max(8, Min(1024, (int) ((top_affinity * 8 + 4) / 5)));
	double		fixed_per_row = (double) (sizeof(AtlTupleRef) + sizeof(uint16) +
										 sizeof(uint8) + sizeof(int32) + 4 + 4 + 8 + 24);
	double		fixed_bytes;

	*budget_out = budget;

	fixed_bytes = fixed_per_row * (double) n_rows + 1024.0 * 1024.0;
	if ((double) available <= fixed_bytes)
		ereport(ERROR,
				(errcode(ERRCODE_OUT_OF_MEMORY),
				 errmsg("ATL repack: hnsw.atl_max_memory budget (%zu MB) cannot hold the per-tuple maps and packing workspace for %u tuples",
						budget / (1024 * 1024), n_rows),
				 errhint("Increase hnsw.atl_max_memory, or increase maintenance_work_mem (auto budget is half of it).")));

	if (cfg->affinity_slots > 0)
		return cfg->affinity_slots;

	return m_auto;
}

/* ----------------------------------------------------------------
 * Row view over the unified counters (with a small direct-mapped memo)
 * ---------------------------------------------------------------- */

#define ATL_MEMO_MAX_ROWS	4096
#define ATL_MEMO_MAX_BYTES	(4 * 1024 * 1024)

typedef struct AtlCountersView
{
	const AtlCounters *counters;
	int			top_affinity;
	int			row_len;
	uint32		memo_len;		/* power of two, 0 = no memo */
	AtlSlot    *memo;			/* memo_len * row_len */
	uint32	   *memo_tag;
	uint32	   *memo_n;
	uint32		current;
}			AtlCountersView;

static int
AtlCompareSlotDesc(const void *a, const void *b)
{
	const AtlSlot *sa = (const AtlSlot *) a;
	const AtlSlot *sb = (const AtlSlot *) b;

	if (sa->weight > sb->weight)
		return -1;
	if (sa->weight < sb->weight)
		return 1;
	if (sa->partner < sb->partner)
		return -1;
	if (sa->partner > sb->partner)
		return 1;
	return 0;
}

/* Copy one row's non-empty slots, sorted by weight desc, at most K. */
static int
AtlExtractRow(const AtlCountersView *view, uint32 row, AtlSlot *out)
{
	const AtlSlot *slots;
	int			n_slots;
	int			n = 0;

	AtlCountersGetRow(view->counters, row, &slots, &n_slots);

	for (int s = 0; s < n_slots; s++)
	{
		if (slots[s].partner != ATL_EMPTY_SLOT)
			out[n++] = slots[s];
	}

	qsort(out, n, sizeof(AtlSlot), AtlCompareSlotDesc);

	if (n > view->top_affinity)
		n = view->top_affinity;
	return n;
}

static void
AtlViewInit(AtlCountersView *view, MemoryContext ctx, AtlCounters *counters,
			int top_affinity)
{
	Size		row_bytes;
	uint32		max_rows;
	uint32		memo_len = 1;

	view->counters = counters;
	view->top_affinity = top_affinity > 0 ? top_affinity : 1;
	view->row_len = Max(counters->m_slots, view->top_affinity);
	view->memo_len = 0;
	view->memo = NULL;
	view->memo_tag = NULL;
	view->memo_n = NULL;
	view->current = 0;

	row_bytes = (Size) view->row_len * sizeof(AtlSlot);
	max_rows = (uint32) Min((Size) ATL_MEMO_MAX_ROWS,
							ATL_MEMO_MAX_BYTES / row_bytes);
	max_rows = Min(max_rows, counters->n_rows);
	while ((uint64) memo_len * 2 <= (uint64) max_rows)
		memo_len *= 2;

	if (max_rows == 0)
		return;

	view->memo_len = memo_len;
	view->memo = (AtlSlot *) MemoryContextAlloc(ctx,
												(Size) memo_len * row_bytes);
	view->memo_tag = (uint32 *) MemoryContextAllocZero(ctx,
													   (Size) memo_len * sizeof(uint32));
	view->memo_n = (uint32 *) MemoryContextAlloc(ctx,
												 (Size) memo_len * sizeof(uint32));
}

static void
AtlViewBegin(void *ctx, uint32_t id)
{
	AtlCountersView *view = (AtlCountersView *) ctx;
	uint32		idx;

	if (view->memo_len == 0 || id >= view->counters->n_rows)
	{
		view->current = UINT32_MAX;
		return;
	}

	idx = id & (view->memo_len - 1);
	if (view->memo_tag[idx] != id + 1)
	{
		view->memo_n[idx] = AtlExtractRow(view, id,
										  &view->memo[(Size) idx * view->row_len]);
		view->memo_tag[idx] = id + 1;
	}
	view->current = idx;
}

static float
AtlViewLookup(void *ctx, uint32_t partner)
{
	AtlCountersView *view = (AtlCountersView *) ctx;
	uint32		idx = view->current;

	if (view->memo_len == 0 || idx == UINT32_MAX)
		return 0.0f;

	{
		AtlSlot    *row = &view->memo[(Size) idx * view->row_len];
		uint32		n = view->memo_n[idx];

		for (uint32 i = 0; i < n; i++)
		{
			if (row[i].partner == partner)
				return row[i].weight;
		}
	}

	return 0.0f;
}

static int
AtlViewTopK(void *ctx, uint32_t id, uint32_t *out, int max)
{
	AtlCountersView *view = (AtlCountersView *) ctx;
	uint32		idx;
	AtlSlot    *row;
	uint32		n;
	int			copied = 0;

	AtlViewBegin(ctx, id);
	if (view->memo_len == 0 || view->current == UINT32_MAX)
		return 0;

	idx = view->current;
	row = &view->memo[(Size) idx * view->row_len];
	n = view->memo_n[idx];

	for (uint32 i = 0; i < n && copied < max; i++)
		out[copied++] = row[i].partner;
	return copied;
}

static float
AtlViewWeight(void *ctx, uint32_t id)
{
	AtlCountersView *view = (AtlCountersView *) ctx;
	const AtlSlot *slots;
	int			n_slots;

	if (id >= view->counters->n_rows)
		return 0.0f;

	{
		/* volatile keeps the summation order fixed across builds */
		volatile float weight = 0.0f;

		AtlCountersGetRow(view->counters, id, &slots, &n_slots);

		for (int s = 0; s < n_slots; s++)
		{
			if (slots[s].partner != ATL_EMPTY_SLOT)
				weight = weight + slots[s].weight;
		}
		return weight;
	}
}

static double
AtlViewRandom(void *ctx)
{
	(void) ctx;
	return RandomDouble();
}

static void *
AtlPalloc(void *ctx, size_t size)
{
	(void) ctx;

	/* the packing and assembly arrays exceed 1 GB at 100M tuples */
	if (size > MaxAllocSize)
		return MemoryContextAllocHuge(CurrentMemoryContext, size);
	return palloc(size);
}

static void
AtlPfree(void *ctx, void *ptr)
{
	(void) ctx;
	pfree(ptr);
}

/* ----------------------------------------------------------------
 * On-disk search used for trace collection (mirrors hnswscan.c)
 * ---------------------------------------------------------------- */

static double
AtlDistance(Datum a, Datum b, HnswSupport *support)
{
	return DatumGetFloat8(FunctionCall2Coll(support->procinfo,
											support->collation, a, b));
}

static void
AtlRecordTrace(AtlQueryTrace *trace, uint32 id, uint8 type, uint8 layer)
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
	trace->entries[trace->nentries].padding = 0;
	trace->nentries++;
}

static HnswElement
AtlMakeElement(BlockNumber blkno, OffsetNumber offno, uint8 level,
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

static int
AtlCompareNearest(const pairingheap_node *a, const pairingheap_node *b,
				  void *arg)
{
	(void) arg;
	if (HnswGetSearchCandidateConst(c_node, a)->distance >
		HnswGetSearchCandidateConst(c_node, b)->distance)
		return -1;

	return 0;
}

static int
AtlCompareFurthest(const pairingheap_node *a, const pairingheap_node *b,
				   void *arg)
{
	(void) arg;
	if (HnswGetSearchCandidateConst(w_node, a)->distance <
		HnswGetSearchCandidateConst(w_node, b)->distance)
		return -1;

	if (HnswGetSearchCandidateConst(w_node, a)->distance >
		HnswGetSearchCandidateConst(w_node, b)->distance)
		return 1;

	return 0;
}

static HnswSearchCandidate *
AtlInitCandidate(HnswElement element, double distance)
{
	char	   *base = NULL;
	HnswSearchCandidate *sc = palloc(sizeof(HnswSearchCandidate));

	HnswPtrStore(base, sc->element, element);
	sc->distance = distance;
	return sc;
}

static HnswSearchCandidate *
AtlEntryCandidate(Relation index, ForkNumber forkNum, HnswElement entryPoint,
				  HnswQuery *q, HnswSupport *support, AtlMaps *maps,
				  AtlQueryTrace *trace, uint64 *element_accesses)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	double		distance;
	HnswSearchCandidate *sc;

	buf = ReadBufferExtended(index, forkNum, entryPoint->blkno, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page,
										  PageGetItemId(page, entryPoint->offno));
	if (!HnswIsElementTuple(etup))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: entry point (%u,%u) is not an ElementTuple",
			 entryPoint->blkno, entryPoint->offno);
	}

	distance = AtlDistance(q->value, PointerGetDatum(&etup->data), support);

	{
		uint8		entryLevel = etup->level;
		uint8		entryVersion = etup->version;
		BlockNumber entryNeighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
		OffsetNumber entryNeighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

		UnlockReleaseBuffer(buf);

		AtlRecordTrace(trace,
					   AtlLocate(maps, entryPoint->blkno, entryPoint->offno,
								 HNSW_ELEMENT_TUPLE_TYPE, "entry point"),
					   HNSW_ELEMENT_TUPLE_TYPE, entryPoint->level);
		(*element_accesses)++;

		entryPoint->level = entryLevel;
		entryPoint->version = entryVersion;
		entryPoint->neighborPage = entryNeighborPage;
		entryPoint->neighborOffno = entryNeighborOffno;
	}

	sc = AtlInitCandidate(entryPoint, distance);
	return sc;
}

/*
 * PrefetchBuffer cannot be used while data files are opened with
 * O_DIRECT (debug_io_direct=data): mdprefetch asserts that
 * IO_DIRECT_DATA is clear, and its posix_fadvise(WILLNEED) readahead
 * fills the OS page cache that the O_DIRECT reads then bypass.
 */
static bool
AtlPrefetchAllowed(void)
{
#if PG_VERSION_NUM >= 160000
	return (io_direct_flags & IO_DIRECT_DATA) == 0;
#else
	return true;
#endif
}

static List *
AtlSearchLayer(Relation index, ForkNumber forkNum, HnswQuery *q, List *ep,
			   int ef, int lc, HnswSupport *support, int m, AtlMaps *maps,
			   AtlQueryTrace *trace, uint64 *element_accesses,
			   uint64 *neighbor_accesses)
{
	List	   *w = NIL;
	pairingheap *C = pairingheap_allocate(AtlCompareNearest, NULL);
	pairingheap *W = pairingheap_allocate(AtlCompareFurthest, NULL);
	int			wlen = 0;
	visited_hash vh;
	visited_hash *v = &vh;
	ListCell   *cell;
	int			lm = HnswGetLayerM(m, lc);
	HnswUnvisited *unvisited = palloc(lm * sizeof(HnswUnvisited));
	int			unvisitedLength;

	v->tids = tidhash_create(CurrentMemoryContext, ef * m * 2, NULL);

	foreach(cell, ep)
	{
		char	   *base = NULL;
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
		char	   *base = NULL;
		HnswElement cElement;
		ItemPointerData indextids[HNSW_MAX_M * 2];
		bool		tidsLoaded;

		c = HnswGetSearchCandidate(c_node, pairingheap_remove_first(C));

		f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
		if (c->distance > f->distance)
			break;

		cElement = HnswPtrAccess(base, c->element);

		/* NeighborTuple access (recorded even if the version check fails,
		 * because the page read happens unconditionally) */
		tidsLoaded = HnswLoadNeighborTids(cElement, indextids, index, m, lm, lc);
		AtlRecordTrace(trace,
					   AtlLocate(maps, cElement->neighborPage,
								 cElement->neighborOffno,
								 HNSW_NEIGHBOR_TUPLE_TYPE,
								 "neighbor tuple"),
					   HNSW_NEIGHBOR_TUPLE_TYPE, (uint8) lc);
		(*neighbor_accesses)++;

		if (!tidsLoaded)
			continue;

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

		/* Layer-0 prefetch of the neighbor ElementTuple pages */
		if (lc == 0 && AtlPrefetchAllowed())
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

			buf = ReadBufferExtended(index, forkNum, blkno, RBM_NORMAL, NULL);
			LockBuffer(buf, BUFFER_LOCK_SHARE);
			page = BufferGetPage(buf);

			etup = (HnswElementTuple) PageGetItem(page,
												  PageGetItemId(page, offno));
			if (!HnswIsElementTuple(etup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: neighbor reference (%u,%u) is not an ElementTuple",
					 blkno, offno);
			}

			eDistance = AtlDistance(q->value, PointerGetDatum(&etup->data),
									support);

			{
				uint8		eLevel = etup->level;
				uint8		eVersion = etup->version;
				BlockNumber eNeighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
				OffsetNumber eNeighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

				UnlockReleaseBuffer(buf);

				AtlRecordTrace(trace,
							   AtlLocate(maps, blkno, offno,
										 HNSW_ELEMENT_TUPLE_TYPE,
										 "neighbor element"),
							   HNSW_ELEMENT_TUPLE_TYPE, (uint8) lc);
				(*element_accesses)++;

				if (!(eDistance < f->distance || alwaysAdd))
					continue;
				if (eLevel < lc)
					continue;

				eElement = AtlMakeElement(blkno, offno, eLevel, eVersion,
										  eNeighborPage, eNeighborOffno);
			}

			{
				HnswSearchCandidate *e = AtlInitCandidate(eElement, eDistance);

				pairingheap_add(C, &e->c_node);
				pairingheap_add(W, &e->w_node);
			}

			wlen++;
			if (wlen > ef)
				pairingheap_remove_first(W);
		}
	}

	while (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *sc;

		sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
		w = lappend(w, sc);
	}

	pfree(unvisited);
	return w;
}

static void
AtlTraceQuery(Relation index, ForkNumber forkNum, uint32 query_id,
			  AtlMaps *maps, HnswSupport *support, int m, int ef_search,
			  AtlAccumulator *acc, uint64 *element_accesses,
			  uint64 *neighbor_accesses)
{
	HnswQuery	q;
	HnswElement entryPoint;
	List	   *ep;
	AtlQueryTrace trace;
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	Datum		value;
	AtlTupleRef loc = maps->loc[query_id];

	buf = ReadBufferExtended(index, forkNum, loc.blkno, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, loc.offno));
	if (!HnswIsElementTuple(etup))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: sample (%u,%u) is not an ElementTuple",
			 loc.blkno, loc.offno);
	}

	value = datumCopy(PointerGetDatum(&etup->data), false, -1);
	UnlockReleaseBuffer(buf);

	q.value = value;

	entryPoint = HnswGetEntryPoint(index);
	if (entryPoint == NULL)
	{
		pfree(DatumGetPointer(value));
		elog(WARNING, "ATL repack: index has no entry point, skipping sample");
		return;
	}

	trace.nentries = 0;
	trace.max_entries = ATL_TRACE_INIT;
	trace.entries = (AtlTraceEntry *)
		palloc((Size) trace.max_entries * sizeof(AtlTraceEntry));

	ep = list_make1(AtlEntryCandidate(index, forkNum, entryPoint, &q,
									  support, maps, &trace,
									  element_accesses));

	for (int lc = entryPoint->level; lc >= 1; lc--)
	{
		List	   *next;

		next = AtlSearchLayer(index, forkNum, &q, ep, 1, lc, support, m,
							  maps, &trace, element_accesses,
							  neighbor_accesses);
		ep = next;
	}

	(void) AtlSearchLayer(index, forkNum, &q, ep, ef_search, 0, support, m,
						  maps, &trace, element_accesses, neighbor_accesses);

	AtlFoldTrace(acc, &trace);
}

/* ----------------------------------------------------------------
 * Convergence early stop over the unified counters
 * ---------------------------------------------------------------- */

typedef struct AtlConvergence
{
	uint32		n_rows;
	uint32	   *rows;
	int			topk;
	AtlSlot    *slot_scratch;
	uint32	   *curr;
	uint32	   *prev;
	int		   *prev_lens;
	bool		has_prev;
	double		last_avg;
	int			streak;
}			AtlConvergence;

static int
AtlTopKPartners(const AtlCounters *counters, uint32 row, int topk,
				AtlSlot *scratch, uint32 *out)
{
	const AtlSlot *slots;
	int			n_slots;
	int			n = 0;

	AtlCountersGetRow(counters, row, &slots, &n_slots);

	/* empty slots are dropped before the sort: their weight is NaN */
	for (int s = 0; s < n_slots; s++)
	{
		if (slots[s].partner != ATL_EMPTY_SLOT)
			scratch[n++] = slots[s];
	}

	qsort(scratch, n, sizeof(AtlSlot), AtlCompareSlotDesc);

	if (n > topk)
		n = topk;
	for (int s = 0; s < n; s++)
		out[s] = scratch[s].partner;

	return n;
}

static double
AtlJaccard(const uint32 *a, int na, const uint32 *b, int nb)
{
	int			inter = 0;

	if (na == 0 && nb == 0)
		return 1.0;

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
AtlConvInit(AtlConvergence *cv, AtlAccumulator *acc)
{
	memset(cv, 0, sizeof(*cv));
	cv->last_avg = -1.0;
	cv->topk = Max(atl_top_affinity, 1);

	cv->n_rows = Min((uint32) ATL_CONV_ROWS, acc->n_tuples);
	if (cv->n_rows == 0)
		return;

	cv->rows = (uint32 *) palloc((Size) cv->n_rows * sizeof(uint32));
	cv->prev = (uint32 *) palloc0((Size) cv->n_rows * cv->topk * sizeof(uint32));
	cv->prev_lens = (int *) palloc0((Size) cv->n_rows * sizeof(int));
	cv->slot_scratch = (AtlSlot *)
		palloc((Size) acc->counters.m_slots * sizeof(AtlSlot));
	cv->curr = (uint32 *) palloc((Size) cv->topk * sizeof(uint32));

	for (uint32 i = 0; i < cv->n_rows; i++)
		cv->rows[i] = (uint32) (RandomDouble() * acc->n_tuples);

	elog(INFO, "ATL repack: convergence watch on %u fixed rows (K=%d)",
		 cv->n_rows, cv->topk);
}

static void
AtlConvFree(AtlConvergence *cv)
{
	if (cv->rows != NULL)
		pfree(cv->rows);
	if (cv->prev != NULL)
		pfree(cv->prev);
	if (cv->prev_lens != NULL)
		pfree(cv->prev_lens);
	if (cv->slot_scratch != NULL)
		pfree(cv->slot_scratch);
	if (cv->curr != NULL)
		pfree(cv->curr);
}

static bool
AtlConvCheck(AtlConvergence *cv, AtlAccumulator *acc)
{
	double		sum = 0.0;
	int			n_compared = 0;

	if (cv->n_rows == 0)
		return false;

	for (uint32 r = 0; r < cv->n_rows; r++)
	{
		int			len;

		if (cv->rows[r] >= acc->n_tuples)
			continue;

		len = AtlTopKPartners(&acc->counters, cv->rows[r], cv->topk,
							  cv->slot_scratch, cv->curr);

		if (cv->has_prev)
		{
			sum += AtlJaccard(cv->curr, len, &cv->prev[(Size) r * cv->topk],
							  cv->prev_lens[r]);
			n_compared++;
		}

		memcpy(&cv->prev[(Size) r * cv->topk], cv->curr,
			   (Size) len * sizeof(uint32));
		cv->prev_lens[r] = len;
	}

	if (!cv->has_prev)
	{
		cv->has_prev = true;
		return false;
	}

	cv->last_avg = n_compared > 0 ? sum / (double) n_compared : 1.0;
	if (cv->last_avg >= ATL_CONV_JACCARD)
		cv->streak++;
	else
		cv->streak = 0;

	return cv->streak >= ATL_CONV_STREAK;
}

/* ----------------------------------------------------------------
 * Stage 3: unified packing over byte-capacity pages, then the
 * size-neutral page assembly
 * ---------------------------------------------------------------- */

typedef struct AtlPacking
{
	AtlPackResult pack;			/* final write order + page plan (assembly output) */
	AtlAssembleResult assembly;	/* assembly statistics */
	size_t	   *sizes;			/* n_tuples sizes incl. ItemIdData */
	size_t		page_capacity;
	int			nominal_k;
	uint32		m_slots;
	Size		budget;
	uint32		logical_pages;	/* pages of the packing before assembly */
	float		logical_ls;		/* LS of the packing before assembly */
}			AtlPacking;

static Size
AtlPageCapacity(void)
{
	return (Size) BLCKSZ - MAXALIGN(SizeOfPageHeaderData) -
		MAXALIGN(sizeof(HnswPageOpaqueData));
}

static void
AtlRunPacking(HnswBuildState *buildstate, AtlMaps *maps,
			  AtlAccumulator *acc, AtlConfig *cfg, AtlPacking *packing,
			  Size *peak_mem)
{
	AtlCountersView view;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlAssembleOptions aopts;
	AtlAssembleResult ares;
	AtlAllocator alloc;
	Relation	index = buildstate->index;
	char		err[256];
	int			rc;
	float		ls;
	float		ls_final;
	uint32		target_pages;
	instr_time	start;
	instr_time	asm_start;

	INSTR_TIME_SET_CURRENT(start);

	packing->sizes = (size_t *) AtlAllocArray(maps->n_tuples, sizeof(size_t));
	for (uint32 id = 0; id < maps->n_tuples; id++)
		/* PageAddItem rounds the tuple length up to MAXALIGN, then adds
		 * one line pointer; mirror that exactly in the byte plan. */
		packing->sizes[id] = (size_t) MAXALIGN(maps->len[id]) +
			sizeof(ItemIdData);

	packing->page_capacity = AtlPageCapacity();
	packing->nominal_k = (int) ((double) packing->page_capacity *
								(double) maps->n_tuples /
								(double) (maps->element_bytes + maps->neighbor_bytes));
	if (packing->nominal_k < 1)
		packing->nominal_k = 1;

	AtlViewInit(&view, buildstate->atl_context, &acc->counters,
				cfg->top_affinity);

	rv.weight = AtlViewWeight;
	rv.begin = AtlViewBegin;
	rv.lookup = AtlViewLookup;
	rv.topk = AtlViewTopK;
	rv.random = AtlViewRandom;
	rv.ctx = &view;

	alloc.alloc = AtlPalloc;
	alloc.free = AtlPfree;
	alloc.ctx = NULL;

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = maps->n_tuples;
	opts.tuple_sizes = packing->sizes;
	opts.page_capacity = packing->page_capacity;
	opts.seed_softmax = cfg->seed_softmax;
	opts.refine_iterations = cfg->refine_iterations;
	opts.top_affinity = cfg->top_affinity;

	rc = atl_pack(&alloc, &rv, &opts, &packing->pack, err, sizeof(err));
	if (rc != ATL_OK)
		elog(ERROR, "ATL repack: packing failed: %s", err);

	/* The locality score is diagnostic only and costs O(n * K) row
	 * reads; hnsw.atl_locality_score turns it on (off by default). */
	ls = atl_locality_score_enabled
		? atl_locality_score(&rv, packing->pack.page_assignment,
							 maps->n_tuples, cfg->top_affinity)
		: 0.0f;
	packing->logical_pages = packing->pack.n_pages;
	packing->logical_ls = ls;

	elog(INFO, "ATL repack: packed %u tuples into %u logical pages "
		 "(capacity %zu B, nominal K=%d, LS=%.2f, refine moves=%u/%d rounds) "
		 "in %.3f ms",
		 maps->n_tuples, packing->pack.n_pages, packing->page_capacity,
		 packing->nominal_k, (double) ls,
		 packing->pack.n_refine_moves, packing->pack.refine_rounds,
		 AtlElapsedMs(start));

	/*
	 * Size-neutral assembly: the new layout gets exactly as many data
	 * pages as the vanilla index it replaces, so the index size (and
	 * with it the buffer share of a fixed-size cache) does not change.
	 */
	INSTR_TIME_SET_CURRENT(asm_start);
	target_pages = RelationGetNumberOfBlocksInFork(index, buildstate->forkNum) -
		HNSW_HEAD_BLKNO;

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = maps->n_tuples;
	aopts.tuple_sizes = packing->sizes;
	aopts.page_capacity = packing->page_capacity;
	aopts.pack_order = packing->pack.order;
	aopts.pack_page_start = packing->pack.page_start;
	aopts.n_pack_pages = packing->pack.n_pages;
	aopts.target_pages = target_pages;

	rc = atl_assemble(&alloc, &rv, &aopts, &ares, err, sizeof(err));
	if (rc != ATL_OK)
		elog(ERROR, "ATL repack: page assembly failed: %s", err);

	ls_final = atl_locality_score_enabled
		? atl_locality_score(&rv, ares.page_assignment,
							 maps->n_tuples, cfg->top_affinity)
		: 0.0f;

	elog(INFO, "ATL repack: assembled %u tuples into %u pages "
		 "(target %u = vanilla data pages): groups=%u free=%u budget=%zu B, "
		 "peeled=%u resplits=%u evictions=%u underfilled=%u, "
		 "LS logical=%.2f physical=%.2f, in %.3f ms",
		 maps->n_tuples, ares.n_pages, target_pages,
		 ares.n_groups, ares.n_free, ares.budget,
		 ares.n_splits, ares.n_resplits, ares.n_evictions, ares.n_underfilled,
		 (double) ls, (double) ls_final, AtlElapsedMs(asm_start));

	packing->assembly = ares;

	/* the assembly output replaces the packing's page plan */
	atl_pack_result_free(&alloc, &packing->pack);
	memset(&packing->pack, 0, sizeof(packing->pack));
	packing->pack.order = ares.order;
	packing->pack.page_assignment = ares.page_assignment;
	packing->pack.page_start = ares.page_start;
	packing->pack.page_used = ares.page_used;
	packing->pack.n_pages = ares.n_pages;
	packing->pack.n_tuples = ares.n_tuples;

	/* Drop the temp view memo before the stage-3 budget check */
	if (view.memo != NULL)
		pfree(view.memo);
	if (view.memo_tag != NULL)
		pfree(view.memo_tag);
	if (view.memo_n != NULL)
		pfree(view.memo_n);

	/* page_assignment is not needed by stage 4 */
	if (packing->pack.page_assignment != NULL)
	{
		AtlPfree(NULL, packing->pack.page_assignment);
		packing->pack.page_assignment = NULL;
	}
}

/* ----------------------------------------------------------------
 * Stage 4: in-place rewrite
 * ---------------------------------------------------------------- */

typedef struct AtlRewritePlan
{
	AtlTupleRef *new_loc;		/* id -> new location */
	uint16	   *page_count;		/* tuples per new page */
	uint32	   *page_start;		/* first order position per new page */
	size_t	   *page_used;
	uint32		n_pages;
	BlockNumber	old_nblocks;
}			AtlRewritePlan;

/* FNV-1a 64 over bytes -- deterministic spot-check fingerprint */
#define ATL_FNV_BASIS UINT64CONST(14695981039346656037)

static uint64
AtlHashBytes(uint64 h, const Pointer p, Size len)
{
	for (Size i = 0; i < len; i++)
	{
		h ^= (uint64) (unsigned char) p[i];
		h *= UINT64CONST(1099511628211);
	}
	return h;
}

typedef struct AtlSpots
{
	int			n;
	uint32		pos[100];
	uint64		hash[100];
}			AtlSpots;

static void
AtlPickSpots(AtlSpots *spots, uint32 n_tuples)
{
	spots->n = Min(100, (int) n_tuples);
	for (int i = 0; i < spots->n; i++)
	{
		spots->pos[i] = (uint32) (((uint64) i * n_tuples) /
								  (uint64) spots->n);
		spots->hash[i] = 0;
	}
}

static uint64
AtlTupleFingerprint(const AtlMaps *maps, uint32 id, Pointer tup, Size len)
{
	uint64		h = ATL_FNV_BASIS;

	if (maps->type[id] == HNSW_ELEMENT_TUPLE_TYPE)
	{
		Size		skip = offsetof(HnswElementTupleData, neighbortid) +
			sizeof(ItemPointerData);

		if (len <= skip)
			return AtlHashBytes(h, tup, len);

		h = AtlHashBytes(h, tup, offsetof(HnswElementTupleData, neighbortid));
		h = AtlHashBytes(h, (char *) tup + skip, len - skip);
	}
	else
		h = AtlHashBytes(h, tup, len);

	return h;
}

/* Remap one old in-tuple pointer to its new location. */
static void
AtlRemapTid(ItemPointer tid, AtlMaps *maps, AtlTupleRef *new_loc,
			uint8 expected_type, const char *what)
{
	BlockNumber	blkno;
	OffsetNumber offno;
	uint32		id;

	if (!ItemPointerIsValid(tid))
		elog(ERROR, "ATL repack: invalid %s pointer during rewrite", what);

	blkno = ItemPointerGetBlockNumber(tid);
	offno = ItemPointerGetOffsetNumber(tid);
	id = AtlLocate(maps, blkno, offno, expected_type, what);
	ItemPointerSet(tid, new_loc[id].blkno, new_loc[id].offno);
}

static void
AtlPlanNewLayout(HnswBuildState *buildstate, AtlMaps *maps,
				 AtlPacking *packing, AtlRewritePlan *plan, Size *peak_mem,
				 AtlConfig *cfg)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlPackResult *pack = &packing->pack;
	uint32		n_pages = pack->n_pages;
	uint32		old_pages;
	instr_time	start;

	INSTR_TIME_SET_CURRENT(start);

	plan->old_nblocks = RelationGetNumberOfBlocksInFork(index, forkNum);
	old_pages = plan->old_nblocks - HNSW_HEAD_BLKNO;
	plan->new_loc = (AtlTupleRef *) AtlAllocArray(maps->n_tuples,
												   sizeof(AtlTupleRef));

	/*
	 * The assembly already fixed the page plan, so it is used as is:
	 * no replay over the order and no re-cut at page capacity.  The
	 * layout must be size-neutral, i.e. occupy exactly the data pages
	 * of the vanilla index it replaces.
	 */
	if (n_pages == 0 || pack->page_start == NULL || pack->page_start[0] != 0)
		elog(ERROR, "ATL repack: the assembled page plan is missing");
	if (n_pages != old_pages)
		elog(ERROR, "ATL repack: assembled %u pages but the vanilla index has %u data pages",
			 n_pages, old_pages);

	plan->n_pages = n_pages;
	plan->page_count = (uint16 *) palloc((Size) n_pages * sizeof(uint16));
	plan->page_start = pack->page_start;
	plan->page_used = pack->page_used;

	/* Fill the per-page tuple counts and the id -> new location map */
	for (uint32 p = 0; p < n_pages; p++)
	{
		uint32		start_pos = pack->page_start[p];
		uint32		end_pos = (p + 1 < n_pages)
			? pack->page_start[p + 1]
			: maps->n_tuples;

		if (start_pos >= end_pos || end_pos - start_pos > PG_UINT16_MAX)
			elog(ERROR, "ATL repack: assembled page %u holds %u tuples",
				 p, end_pos - start_pos);

		plan->page_count[p] = (uint16) (end_pos - start_pos);

		for (uint32 i = start_pos; i < end_pos; i++)
		{
			uint32		id = pack->order[i];

			plan->new_loc[id].blkno = (BlockNumber) (HNSW_HEAD_BLKNO + p);
			plan->new_loc[id].offno = (OffsetNumber) (i - start_pos + 1);
		}
	}

	elog(INFO, "ATL repack: stage 4 layout planned: %u pages "
		 "(vanilla data pages %u, packing had %u logical pages), %.3f ms",
		 n_pages, old_pages, packing->logical_pages, AtlElapsedMs(start));

	AtlCheckBudget(buildstate->atl_context, cfg, peak_mem,
				   "stage 4 relocation planning");
}

/*
 * Pass 1 walks the packed order, i.e. the old pages in random order.
 * The read of the old page that the order visits ATL_PASS1_PAGE_AHEAD
 * positions from now is issued early (batch 2 D6b of the GPO repack),
 * and a flat-array prefetch covers the relocation lookup of every
 * neighbor pointer (D6a).  Both are hints only: the loop performs the
 * authoritative loads and checks.
 */
#define ATL_PASS1_PAGE_AHEAD 128

#if defined(__GNUC__) || defined(__clang__)
#define ATL_PREFETCH(addr)	__builtin_prefetch((addr))
#else
#define ATL_PREFETCH(addr)	((void) 0)
#endif

static void
AtlPrefetchAhead(Relation index, ForkNumber forkNum, const AtlMaps *maps,
				 const uint32 *order, uint32 n, uint32 s,
				 BlockNumber *last_blk)
{
	BlockNumber	blkno;

	if (!AtlPrefetchAllowed())
		return;

	s += ATL_PASS1_PAGE_AHEAD;
	if (s >= n)
		return;

	blkno = maps->loc[order[s]].blkno;
	if (blkno != *last_blk)
	{
		PrefetchBuffer(index, forkNum, blkno);
		*last_blk = blkno;
	}
}

/* Prefetch the relocation entry of one old pointer. */
static inline void
AtlPrefetchRemap(const AtlMaps *maps, const AtlTupleRef *new_loc,
				 ItemPointer tid)
{
	BlockNumber	blkno = ItemPointerGetBlockNumber(tid);
	OffsetNumber offno = ItemPointerGetOffsetNumber(tid);
	uint32		slot;

	if (blkno < HNSW_HEAD_BLKNO || blkno >= maps->n_blocks ||
		offno < FirstOffsetNumber)
		return;

	ATL_PREFETCH(&maps->page_base[blkno]);
	slot = maps->page_base[blkno] + (uint32) (offno - FirstOffsetNumber);
	if (slot < maps->page_base[blkno + 1])
		ATL_PREFETCH(&new_loc[slot]);
}

static void
AtlExtractTuples(HnswBuildState *buildstate, AtlMaps *maps,
				 AtlPacking *packing, AtlRewritePlan *plan, BufFile *file,
				 AtlSpots *spots, Pointer scratch)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlPackResult *pack = &packing->pack;
	uint32		n = maps->n_tuples;
	uint32		spot_cursor = 0;
	BlockNumber	last_blk = InvalidBlockNumber;

	for (uint32 s = 0; s < n; s++)
	{
		uint32		id = pack->order[s];
		AtlTupleRef loc = maps->loc[id];
		uint16		expected_len = maps->len[id];
		Buffer		buf;
		Page		page;
		ItemId		iid;
		Size		tuplen;
		uint16		len16;

		AtlPrefetchAhead(index, forkNum, maps, pack->order, n, s, &last_blk);

		buf = ReadBufferExtended(index, forkNum, loc.blkno, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		iid = PageGetItemId(page, loc.offno);

		if (!ItemIdIsNormal(iid))
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: tuple (%u,%u) disappeared during rewrite",
				 loc.blkno, loc.offno);
		}

		tuplen = ItemIdGetLength(iid);
		if (tuplen != (Size) expected_len || tuplen > HNSW_TUPLE_ALLOC_SIZE)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: tuple (%u,%u) has length %zu, expected %u",
				 loc.blkno, loc.offno, tuplen, expected_len);
		}

		memcpy(scratch, PageGetItem(page, iid), tuplen);
		UnlockReleaseBuffer(buf);

		if (maps->type[id] == HNSW_ELEMENT_TUPLE_TYPE)
		{
			HnswElementTuple etup = (HnswElementTuple) scratch;

			if (!HnswIsElementTuple(etup))
				elog(ERROR, "ATL repack: (%u,%u) no longer holds an ElementTuple",
					 loc.blkno, loc.offno);

			AtlRemapTid(&etup->neighbortid, maps, plan->new_loc,
						HNSW_NEIGHBOR_TUPLE_TYPE, "neighbortid");
		}
		else
		{
			HnswNeighborTuple ntup = (HnswNeighborTuple) scratch;
			Size		max_count;

			if (!HnswIsNeighborTuple(ntup))
				elog(ERROR, "ATL repack: (%u,%u) no longer holds a NeighborTuple",
					 loc.blkno, loc.offno);

			if (tuplen < offsetof(HnswNeighborTupleData, indextids))
				elog(ERROR, "ATL repack: NeighborTuple at (%u,%u) is shorter than its header",
					 loc.blkno, loc.offno);
			max_count = (tuplen - offsetof(HnswNeighborTupleData, indextids)) /
				sizeof(ItemPointerData);
			if ((Size) ntup->count > max_count)
				elog(ERROR, "ATL repack: NeighborTuple at (%u,%u) claims %u entries but holds at most %zu",
					 loc.blkno, loc.offno, ntup->count, max_count);

			/* warm the relocation entries before remapping */
			for (int i = 0; i < ntup->count; i++)
			{
				if (ItemPointerIsValid(&ntup->indextids[i]))
					AtlPrefetchRemap(maps, plan->new_loc, &ntup->indextids[i]);
			}

			for (int i = 0; i < ntup->count; i++)
			{
				if (ItemPointerIsValid(&ntup->indextids[i]))
					AtlRemapTid(&ntup->indextids[i], maps, plan->new_loc,
								HNSW_ELEMENT_TUPLE_TYPE, "indextid");
			}
		}

		if (spot_cursor < (uint32) spots->n && spots->pos[spot_cursor] == s)
		{
			spots->hash[spot_cursor] = AtlTupleFingerprint(maps, id, scratch,
														   expected_len);
			spot_cursor++;
		}

		len16 = expected_len;
		BufFileWrite(file, &len16, sizeof(uint16));
		BufFileWrite(file, scratch, expected_len);

		if ((s & 0x3FF) == 0)
			CHECK_FOR_INTERRUPTS();
	}
}

/* Everything the per-page verification needs. */
typedef struct AtlVerifyCtx
{
	const AtlMaps *maps;
	const AtlRewritePlan *plan;
	const AtlPackResult *pack;
	const AtlSpots *spots;
	uint32		spot_cursor;
	uint32		total;			/* tuples verified so far */
	uint64		ptr_checks;
	int			spots_passed;
}			AtlVerifyCtx;

/*
 * A pointer of the new chain must address a planned slot whose tuple
 * has the expected type.
 */
static bool
AtlCheckTarget(const AtlVerifyCtx *ctx, ItemPointer tid, uint8 expected_type)
{
	BlockNumber	t_blk = ItemPointerGetBlockNumber(tid);
	OffsetNumber t_off = ItemPointerGetOffsetNumber(tid);
	uint32		target_pos;
	uint32		target_id;

	if (!ItemPointerIsValid(tid) ||
		t_blk < HNSW_HEAD_BLKNO ||
		t_blk >= HNSW_HEAD_BLKNO + ctx->plan->n_pages ||
		t_off < FirstOffsetNumber ||
		t_off > (OffsetNumber) ctx->plan->page_count[t_blk - HNSW_HEAD_BLKNO])
		return false;

	target_pos = ctx->plan->page_start[t_blk - HNSW_HEAD_BLKNO] +
		(t_off - FirstOffsetNumber);
	if (target_pos >= ctx->maps->n_tuples)
		return false;

	target_id = ctx->pack->order[target_pos];
	return ctx->maps->type[target_id] == expected_type;
}

/*
 * Verify one freshly filled page (batch 2 D4 of the GPO repack):
 * tuple count and chain link, per-tuple length and type, pointer
 * closure into the new chain including the target types, and the
 * payload fingerprints recorded in pass 1.  Called with the page
 * buffer locked exclusively and not yet dirty; errors release the
 * buffer first.  pos_base is the packed position of the page's first
 * tuple.
 */
static void
AtlVerifyFilledPage(Buffer buf, Page page, BlockNumber blkno, int n_tuples,
					uint32 pos_base, AtlVerifyCtx *ctx)
{
	const AtlMaps *maps = ctx->maps;
	const AtlRewritePlan *plan = ctx->plan;
	const AtlPackResult *pack = ctx->pack;
	uint32		p = blkno - HNSW_HEAD_BLKNO;
	OffsetNumber maxoffno = PageGetMaxOffsetNumber(page);
	uint32		pos = pos_base;

	if (maxoffno != (OffsetNumber) n_tuples)
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: verification failed: block %u holds %u tuples, expected %u",
			 blkno, maxoffno, n_tuples);
	}

	if (HnswPageGetOpaque(page)->nextblkno !=
		((p + 1 < plan->n_pages)
		 ? (BlockNumber) (HNSW_HEAD_BLKNO + p + 1)
		 : InvalidBlockNumber))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: verification failed: block %u has a broken nextblkno link",
			 blkno);
	}

	for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno++)
	{
		ItemId		iid = PageGetItemId(page, offno);
		Pointer		tup = PageGetItem(page, iid);
		uint32		id;

		if (pos >= maps->n_tuples)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: verification failed: more tuples on the new chain than planned");
		}
		id = pack->order[pos];

		if (ItemIdGetLength(iid) != (Size) maps->len[id])
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: verification failed: tuple at (%u,%u) has length %u, expected %u",
				 blkno, offno, (uint32) ItemIdGetLength(iid), maps->len[id]);
		}

		if (maps->type[id] == HNSW_ELEMENT_TUPLE_TYPE)
		{
			HnswElementTuple etup = (HnswElementTuple) tup;

			if (!HnswIsElementTuple(etup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: (%u,%u) is not an ElementTuple",
					 blkno, offno);
			}

			if (!AtlCheckTarget(ctx, &etup->neighbortid,
								HNSW_NEIGHBOR_TUPLE_TYPE))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: neighbortid (%u,%u) of (%u,%u) does not address a NeighborTuple of the new chain",
					 ItemPointerGetBlockNumber(&etup->neighbortid),
					 ItemPointerGetOffsetNumber(&etup->neighbortid),
					 blkno, offno);
			}
		}
		else
		{
			HnswNeighborTuple ntup = (HnswNeighborTuple) tup;

			if (!HnswIsNeighborTuple(ntup))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: (%u,%u) is not a NeighborTuple",
					 blkno, offno);
			}

			/* Invalid slots can occur mid-list (each layer pads its own
			 * segment), so every entry is inspected. */
			for (int i = 0; i < ntup->count; i++)
			{
				ItemPointer tid = &ntup->indextids[i];

				if (!ItemPointerIsValid(tid))
					continue;

				if (!AtlCheckTarget(ctx, tid, HNSW_ELEMENT_TUPLE_TYPE))
				{
					UnlockReleaseBuffer(buf);
					elog(ERROR, "ATL repack: verification failed: neighbor pointer (%u,%u) of (%u,%u) does not address an ElementTuple of the new chain",
						 ItemPointerGetBlockNumber(tid),
						 ItemPointerGetOffsetNumber(tid), blkno, offno);
				}
				ctx->ptr_checks++;
			}
		}

		if (ctx->spot_cursor < (uint32) ctx->spots->n &&
			ctx->spots->pos[ctx->spot_cursor] == pos)
		{
			if (AtlTupleFingerprint(maps, id, tup, ItemIdGetLength(iid)) !=
				ctx->spots->hash[ctx->spot_cursor])
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: verification failed: payload of tuple at (%u,%u) changed",
					 blkno, offno);
			}
			ctx->spots_passed++;
			ctx->spot_cursor++;
		}

		pos++;
		ctx->total++;
	}
}

/*
 * Zero-reinit one data block of the new layout and fill it
 * sequentially from the temp file.  The layout is size-neutral, so
 * every block exists already and is recycled with RBM_ZERO_AND_LOCK
 * (no disk read, page zeroed in memory).  The page is verified while
 * it is still locked, which replaces a second read of the whole index.
 */
static void
AtlFillPage(Relation index, ForkNumber forkNum, BlockNumber blkno,
			BlockNumber nextblkno, BufFile *file, int n_tuples,
			Pointer scratch, uint32 pos_base, AtlVerifyCtx *ctx)
{
	Buffer		buf;
	Page		page;

	buf = ReadBufferExtended(index, forkNum, blkno, RBM_ZERO_AND_LOCK, NULL);

	if (BufferGetBlockNumber(buf) != blkno)
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: page allocation returned block %u, expected %u",
			 BufferGetBlockNumber(buf), blkno);
	}

	page = BufferGetPage(buf);
	HnswInitPage(buf, page);
	HnswPageGetOpaque(page)->nextblkno = nextblkno;

	for (int i = 0; i < n_tuples; i++)
	{
		uint16		len;

		BufFileReadExact(file, &len, sizeof(uint16));
		if (len > HNSW_TUPLE_ALLOC_SIZE)
		{
			UnlockReleaseBuffer(buf);
			elog(ERROR, "ATL repack: corrupt temp record length %u", len);
		}
		BufFileReadExact(file, scratch, len);

		{
			OffsetNumber offno = PageAddItem(page, (Item) scratch, len,
											 InvalidOffsetNumber, false, false);

			if (offno != (OffsetNumber) (FirstOffsetNumber + i))
			{
				UnlockReleaseBuffer(buf);
				elog(ERROR, "ATL repack: tuple %d of new block %u landed at offset %u",
					 i, blkno, offno);
			}
		}
	}

	/* still locked and clean: inspect the page before it goes dirty */
	AtlVerifyFilledPage(buf, page, blkno, n_tuples, pos_base, ctx);

	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);
	CHECK_FOR_INTERRUPTS();
}

/*
 * Closure checks that need every page: the tuple total, the page
 * counts, and the metapage entry and insert locations.
 */
static void
AtlVerifyFinish(Relation index, ForkNumber forkNum, AtlVerifyCtx *ctx)
{
	uint64		sum_counts = 0;
	Buffer		buf;
	Page		page;
	HnswMetaPage metap;

	if (ctx->total != ctx->maps->n_tuples)
		elog(ERROR, "ATL repack: verification failed: %u tuples on the new chain, expected %u",
			 ctx->total, ctx->maps->n_tuples);

	for (uint32 p = 0; p < ctx->plan->n_pages; p++)
		sum_counts += ctx->plan->page_count[p];
	if (sum_counts != ctx->maps->n_tuples)
		elog(ERROR, "ATL repack: verification failed: page counts sum to %llu, expected %u",
			 (unsigned long long) sum_counts, ctx->maps->n_tuples);

	buf = ReadBufferExtended(index, forkNum, HNSW_METAPAGE_BLKNO,
							 RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	metap = HnswPageGetMeta(page);

	if (metap->entryBlkno < HNSW_HEAD_BLKNO ||
		metap->entryBlkno >= HNSW_HEAD_BLKNO + ctx->plan->n_pages ||
		metap->entryOffno < FirstOffsetNumber ||
		metap->entryOffno >
		(OffsetNumber) ctx->plan->page_count[metap->entryBlkno - HNSW_HEAD_BLKNO] ||
		metap->insertPage !=
		(BlockNumber) (HNSW_HEAD_BLKNO + ctx->plan->n_pages - 1))
	{
		UnlockReleaseBuffer(buf);
		elog(ERROR, "ATL repack: verification failed: metapage entry/insert locations do not match the new chain");
	}
	UnlockReleaseBuffer(buf);
}

static void
AtlRewritePackedLayout(HnswBuildState *buildstate, AtlMaps *maps,
					   AtlPacking *packing, AtlConfig *cfg, Size *peak_mem)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlRewritePlan plan;
	AtlVerifyCtx vctx;
	BufFile    *file;
	Pointer		scratch;
	HnswElement	entryPoint;
	AtlSpots	spots;
	uint32		entry_id;
	BlockNumber	new_nblocks;
	instr_time	total_start;
	instr_time	stage_start;
	double		plan_ms;
	double		extract_ms;
	double		rewrite_ms;
	double		verify_ms;

	INSTR_TIME_SET_CURRENT(total_start);
	memset(&plan, 0, sizeof(plan));
	memset(&vctx, 0, sizeof(vctx));

	entryPoint = HnswGetEntryPoint(index);
	if (entryPoint == NULL)
		elog(ERROR, "ATL repack: stage 4 requires an entry point");
	entry_id = AtlLocate(maps, entryPoint->blkno, entryPoint->offno,
						 HNSW_ELEMENT_TUPLE_TYPE, "entry point");

	elog(INFO, "ATL repack: stage 4 rewriting the index in packed order "
		 "(two-pass, in-place, single chain)");

	/* ---- plan ---- */
	INSTR_TIME_SET_CURRENT(stage_start);
	AtlPlanNewLayout(buildstate, maps, packing, &plan, peak_mem, cfg);
	plan_ms = AtlElapsedMs(stage_start);

	/* every refilled page is checked against the plan while it is
	 * still locked (pass 2) */
	vctx.maps = maps;
	vctx.plan = &plan;
	vctx.pack = &packing->pack;
	vctx.spots = &spots;

	/* ---- pass 1: extract + pointer translation into a temp file ---- */
	INSTR_TIME_SET_CURRENT(stage_start);
	scratch = (Pointer) palloc(HNSW_TUPLE_ALLOC_SIZE);
	file = BufFileCreateTemp(false);
	AtlPickSpots(&spots, maps->n_tuples);

	AtlExtractTuples(buildstate, maps, packing, &plan, file, &spots, scratch);

	if (BufFileSeek(file, 0, 0, SEEK_SET) != 0)
		elog(ERROR, "ATL repack: cannot rewind the tuple temp file");

	extract_ms = AtlElapsedMs(stage_start);
	elog(INFO, "ATL repack: pass 1 extracted %u tuples in %.3f ms "
		 "(temp file %.1f MB on disk, not charged to the memory budget)",
		 maps->n_tuples, extract_ms,
		 (double) BufFileSize(file) / (1024.0 * 1024.0));

	AtlCheckBudget(buildstate->atl_context, cfg, peak_mem,
				   "stage 4 extraction");

	/* ---- pass 2: refill every data page, verify it, finish the metapage ---- */
	INSTR_TIME_SET_CURRENT(stage_start);

	for (uint32 p = 0; p < plan.n_pages; p++)
		AtlFillPage(index, forkNum, HNSW_HEAD_BLKNO + p,
					(p + 1 < plan.n_pages)
					? (BlockNumber) (HNSW_HEAD_BLKNO + p + 1)
					: InvalidBlockNumber,
					file, plan.page_count[p], scratch, plan.page_start[p],
					&vctx);

	BufFileClose(file);
	file = NULL;

	/*
	 * Size-neutral by construction: every old data page was refilled in
	 * place, so the relation is neither extended nor truncated.  The
	 * page counts were already checked in AtlPlanNewLayout(); this
	 * confirms the relation on disk.
	 */
	new_nblocks = RelationGetNumberOfBlocksInFork(index, forkNum);
	if (new_nblocks != plan.old_nblocks)
		elog(ERROR, "ATL repack: the rewrite changed the index from %u to %u blocks",
			 plan.old_nblocks, new_nblocks);

	/* Metapage: entry point + insert page.  Build-time discipline:
	 * plain MarkBufferDirty, no GenericXLog (BuildIndex's
	 * log_newpage_range covers WAL after this returns). */
	{
		Buffer		buf;
		Page		page;
		HnswMetaPage metap;
		AtlTupleRef	new_entry = plan.new_loc[entry_id];

		buf = ReadBufferExtended(index, forkNum, HNSW_METAPAGE_BLKNO,
								 RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		page = BufferGetPage(buf);
		metap = HnswPageGetMeta(page);

		metap->entryBlkno = new_entry.blkno;
		metap->entryOffno = new_entry.offno;
		/* entryLevel is unchanged: the tuple content is preserved */
		metap->insertPage = HNSW_HEAD_BLKNO + plan.n_pages - 1;

		MarkBufferDirty(buf);
		UnlockReleaseBuffer(buf);
	}

	rewrite_ms = AtlElapsedMs(stage_start);
	elog(INFO, "ATL repack: pass 2 rewrote %u pages in %.3f ms",
		 plan.n_pages, rewrite_ms);

	AtlCheckBudget(buildstate->atl_context, cfg, peak_mem,
				   "stage 4 rewrite");

	/* ---- closure checks that need every page (the per-page checks
	 * already ran inside pass 2) ---- */
	INSTR_TIME_SET_CURRENT(stage_start);
	AtlVerifyFinish(index, forkNum, &vctx);
	verify_ms = AtlElapsedMs(stage_start);

	elog(INFO, "ATL repack: rewrite verified (%llu neighbor pointers, "
		 "%d spot checks; pages checked while being filled) in %.3f ms",
		 (unsigned long long) vctx.ptr_checks, vctx.spots_passed, verify_ms);

	elog(INFO, "ATL repack timing: plan=%.3f ms, pass1=%.3f ms, "
		 "pass2+finish=%.3f ms, verify=%.3f ms, stage 4 total=%.3f ms",
		 plan_ms, extract_ms, rewrite_ms, verify_ms,
		 AtlElapsedMs(total_start));
	elog(INFO, "ATL repack memory: peak pipeline context %llu MB",
		 (unsigned long long) (*peak_mem >> 20));

	elog(NOTICE, "ATL repack complete (single-chain, %u data pages, "
		 "size-neutral), old_blocks=%u new_blocks=%u",
		 plan.n_pages, plan.old_nblocks, new_nblocks);
}

/* ----------------------------------------------------------------
 * Stages 1-3 driver
 * ---------------------------------------------------------------- */

static bool
AtlRepackRun(HnswBuildState *buildstate, AtlMaps *out_maps,
			 AtlPacking *packing, Size *peak_mem)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	AtlConfig	cfg;
	AtlMaps		maps;
	AtlAccumulator acc;
	AtlConvergence conv;
	atl_tidhash_hash *sample_hash;
	uint32	   *resolved = NULL;
	uint32	   *reservoir;
	uint32	   *queries;
	int			n_resolved = 0;
	int			n_reservoir = 0;
	uint64		elements_seen = 0;
	int			n_queries = 0;
	int			S;
	int			m;
	uint64		element_accesses = 0;
	uint64		neighbor_accesses = 0;
	int			completed = 0;
	bool		early_stop = false;
	instr_time	total_start;
	instr_time	stage_start;
	double		id_ms;
	double		trace_ms;
	double		pack_ms;
	int			slots;

	AtlPopulateConfig(&cfg);
	INSTR_TIME_SET_CURRENT(total_start);

	if (forkNum != MAIN_FORKNUM)
	{
		elog(INFO, "ATL repack: skipped for fork \"%s\" (main fork only)",
			 forkNames[forkNum]);
		return false;
	}

	memset(&maps, 0, sizeof(maps));
	memset(&acc, 0, sizeof(acc));
	memset(packing, 0, sizeof(*packing));

	elog(INFO, "ATL repack: running stages 1-3 on the materialized "
		 "single-chain index (atl_enable=%s, atl_repack=%s)",
		 atl_enable ? "on" : "off", atl_repack ? "on" : "off");

	/* ---- Stage 1 ---- */
	INSTR_TIME_SET_CURRENT(stage_start);

	sample_hash = atl_tidhash_create(CurrentMemoryContext, 64, NULL);
	if (buildstate->atl_n_samples > 0)
	{
		for (int i = 0; i < buildstate->atl_n_samples; i++)
		{
			AtlSampleEntry *se;
			bool		found;

			se = atl_tidhash_insert(sample_hash,
									buildstate->atl_samples[i], &found);
			if (!found)
				se->resolved = false;
		}
	}

	S = cfg.sample_queries;
	if (S <= 0)
		S = 1;
	reservoir = (uint32 *) palloc((Size) S * sizeof(uint32));

	AtlAssignPhysicalIds(buildstate, &maps, sample_hash,
						 &n_resolved, reservoir, S, &n_reservoir,
						 &elements_seen);

	/* Compact the resolved sample set.  Iterate the hash rather than
	 * the raw reservoir: HOT chains can offer the same root heap TID
	 * more than once, and the hash has already deduplicated them. */
	if (n_resolved > 0)
	{
		atl_tidhash_iterator it;
		AtlSampleEntry *se;
		int			n_dense = 0;

		resolved = (uint32 *) palloc((Size) n_resolved * sizeof(uint32));

		atl_tidhash_start_iterate(sample_hash, &it);
		while ((se = atl_tidhash_iterate(sample_hash, &it)) != NULL)
		{
			if (se->resolved)
				resolved[n_dense++] = se->id;
		}
		n_resolved = n_dense;
	}

	id_ms = AtlElapsedMs(stage_start);
	elog(INFO, "ATL repack: assigned %u unified tuple IDs "
		 "(E=%u N=%u) on %u data pages in %.3f ms; element bytes=%.1f MB "
		 "neighbor bytes=%.1f MB",
		 maps.n_tuples, maps.n_elements, maps.n_neighbors, maps.n_pages,
		 id_ms,
		 (double) maps.element_bytes / (1024.0 * 1024.0),
		 (double) maps.neighbor_bytes / (1024.0 * 1024.0));

	/* A map array sized to the tuple count is the stage-1 bulk */
	{
		Size		map_bytes = (Size) maps.n_tuples *
			(sizeof(AtlTupleRef) + sizeof(uint16) + sizeof(uint8));

		elog(INFO, "ATL repack: ID maps %.1f MB",
			 (double) map_bytes / (1024.0 * 1024.0));
	}

	AtlCheckBudget(buildstate->atl_context, &cfg, peak_mem,
				   "stage 1 physical ID maps");

	if (maps.n_tuples == 0 || maps.n_elements == 0)
	{
		elog(INFO, "ATL repack: empty index, nothing to do");
		return false;
	}

	/* Query set: serial BuildCallback samples, else the page reservoir */
	S = cfg.sample_queries;
	if (S <= 0)
	{
		elog(INFO, "ATL repack: sample_queries=%d, skipping trace", S);
		return false;
	}
	if (S > (int) maps.n_elements)
		S = (int) maps.n_elements;

	if (n_resolved > 0)
	{
		queries = resolved;
		n_queries = Min(S, n_resolved);
		elog(INFO, "ATL repack: %d / %d heap samples resolved, tracing %d",
			 n_resolved, buildstate->atl_n_samples, n_queries);
	}
	else
	{
		queries = reservoir;
		n_queries = Min(S, n_reservoir);
		elog(NOTICE, "ATL repack: no heap samples (parallel build), "
			 "using the %d-element page-scan reservoir", n_queries);
	}

	/* ---- Stage 2 counters ---- */
	slots = AtlChooseSlots(&cfg, maps.n_tuples, &packing->budget);
	packing->m_slots = slots;

	AtlInitCounters(&acc.counters, buildstate->atl_context, maps.n_tuples, slots);
	acc.n_tuples = maps.n_tuples;
	acc.n_completed = 0;
	acc.effective_window = cfg.window > 0 ? cfg.window : 100;
	acc.effective_lambda = cfg.decay_lambda > 0.0
		? (float) cfg.decay_lambda
		: (float) acc.effective_window / 3.0f;
	if (acc.effective_lambda < FLT_MIN)
		acc.effective_lambda = (float) acc.effective_window / 3.0f;

	elog(INFO, "ATL repack: unified sparse counters: rows=%u M=%d "
		 "(%.1f MB if dense), window=%d, lambda=%.2f",
		 maps.n_tuples, slots,
		 (double) (Size) maps.n_tuples * slots * sizeof(AtlSlot) / (1024.0 * 1024.0),
		 acc.effective_window, (double) acc.effective_lambda);

	AtlCheckBudget(buildstate->atl_context, &cfg, peak_mem,
				   "stage 2 bounded counters");

	HnswGetMetaPageInfo(index, &m, NULL);

	INSTR_TIME_SET_CURRENT(stage_start);
	AtlConvInit(&conv, &acc);
	{
		MemoryContext qctx = AllocSetContextCreate(buildstate->atl_context,
												   "ATL repack query context",
												   ALLOCSET_DEFAULT_SIZES);
		int			ef_search = cfg.ef_search > 0 ? cfg.ef_search : 64;

		for (int i = 0; i < n_queries; i++)
		{
			MemoryContext oldCtx = MemoryContextSwitchTo(qctx);

			AtlTraceQuery(index, forkNum, queries[i], &maps,
						  &buildstate->support, m, ef_search, &acc,
						  &element_accesses, &neighbor_accesses);

			MemoryContextSwitchTo(oldCtx);
			MemoryContextReset(qctx);

			acc.n_completed++;
			completed++;
			CHECK_FOR_INTERRUPTS();

			if ((i + 1) % ATL_CONV_INTERVAL == 0)
			{
				AtlCheckBudget(buildstate->atl_context, &cfg, peak_mem,
							   "stage 2 trace accumulation");

				if (AtlConvCheck(&conv, &acc))
				{
					early_stop = true;
					elog(INFO, "ATL repack: early stop after %d queries "
						 "(top-K Jaccard %.4f >= %.2f for %d consecutive checks)",
						 completed, conv.last_avg, ATL_CONV_JACCARD,
						 conv.streak);
					break;
				}
			}
		}

		MemoryContextDelete(qctx);
	}
	trace_ms = AtlElapsedMs(stage_start);
	elog(INFO, "ATL repack: traced %d / %d samples in %.3f ms%s; "
		 "avg accesses/query: element=%.1f neighbor=%.1f",
		 completed, n_queries, trace_ms, early_stop ? " (early stop)" : "",
		 completed > 0 ? (double) element_accesses / completed : 0.0,
		 completed > 0 ? (double) neighbor_accesses / completed : 0.0);

	AtlLogCounters(&acc.counters);
	AtlConvFree(&conv);

	if (acc.n_completed == 0)
	{
		elog(WARNING, "ATL repack: no traces collected, skipping packing");
		AtlFreeCounters(&acc.counters);
		return false;
	}

	/* compact the sparse rows before the packing reads them */
	AtlFinalizeCounters(&acc.counters);

	/* ---- Stage 3 ---- */
	INSTR_TIME_SET_CURRENT(stage_start);
	AtlRunPacking(buildstate, &maps, &acc, &cfg, packing, peak_mem);
	pack_ms = AtlElapsedMs(stage_start);
	AtlCheckBudget(buildstate->atl_context, &cfg, peak_mem,
				   "stage 3 packing");

	AtlFreeCounters(&acc.counters);

	/* Project stage 4's persistent allocation (new locations) */
	{
		Size		used = MemoryContextMemAllocated(buildstate->atl_context, true);
		Size		projected = used +
			(Size) maps.n_tuples * sizeof(AtlTupleRef) + 1024 * 1024;

		if (projected > packing->budget)
			ereport(ERROR,
					(errcode(ERRCODE_OUT_OF_MEMORY),
					 errmsg("ATL repack: projected stage 4 memory (%zu MB) exceeds hnsw.atl_max_memory budget (%zu MB)",
							projected / (1024 * 1024),
							packing->budget / (1024 * 1024))));
	}

	elog(INFO, "ATL repack timing: ID assignment=%.3f ms, trace=%.3f ms, "
		 "packing=%.3f ms, stages 1-3 total=%.3f ms",
		 id_ms, trace_ms, pack_ms, AtlElapsedMs(total_start));
	elog(INFO, "ATL repack memory: peak pipeline context %llu MB (stages 1-3)",
		 (unsigned long long) (*peak_mem >> 20));

	*out_maps = maps;
	return true;
}

/* ----------------------------------------------------------------
 * Entry point
 * ---------------------------------------------------------------- */

void
AtlRepackMain(HnswBuildState *buildstate)
{
	MemoryContext atl_ctx;
	MemoryContext oldCtx;
	AtlMaps		maps;
	AtlPacking	packing;
	AtlConfig	cfg;
	Size		peak_mem = 0;
	bool		packed;

	if (!AtlEnabled())
		return;

	AtlPopulateConfig(&cfg);

	atl_ctx = AllocSetContextCreate(CurrentMemoryContext,
									"ATL repack context",
									ALLOCSET_DEFAULT_SIZES);
	buildstate->atl_context = atl_ctx;

	oldCtx = MemoryContextSwitchTo(atl_ctx);

	memset(&maps, 0, sizeof(maps));
	memset(&packing, 0, sizeof(packing));

	/* Stages 1-3 are read-only: catch and keep the vanilla layout */
	PG_TRY();
	{
		packed = AtlRepackRun(buildstate, &maps, &packing, &peak_mem);
	}
	PG_CATCH();
	{
		ErrorData  *errdata;

		MemoryContextSwitchTo(oldCtx);
		errdata = CopyErrorData();
		FlushErrorState();

		MemoryContextDelete(atl_ctx);
		buildstate->atl_context = NULL;
		AtlRepackFreeSamples(buildstate);

		ereport(WARNING,
				(errmsg("ATL repack aborted; falling back to default layout"),
				 errdetail("%s", errdata->message ? errdata->message
						   : "unknown error")));
		FreeErrorData(errdata);
		return;
	}
	PG_END_TRY();

	if (!packed)
	{
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(atl_ctx);
		buildstate->atl_context = NULL;
		AtlRepackFreeSamples(buildstate);
		return;
	}

	/* Stage 4 rewrites pages in place: no catch-and-continue */
	AtlRewritePackedLayout(buildstate, &maps, &packing, &cfg, &peak_mem);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(atl_ctx);
	buildstate->atl_context = NULL;
	AtlRepackFreeSamples(buildstate);
}
