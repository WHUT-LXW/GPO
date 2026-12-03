/*
 * atlpack.h -- ATL (Affinity-aware Tuple Layout) packing core
 *
 * Pure C: this file and atlpack.c must NOT include postgres.h and must
 * be compilable with a plain C compiler.  The PostgreSQL glue
 * (hnswatl.c) supplies palloc/pfree through AtlAllocator and reads
 * the per-tuple affinities through AtlRowView callbacks.  Keeping the
 * grouping / capacity / ordering logic free of PostgreSQL lets
 * test/atl/atlpack_test.c exercise it standalone.
 *
 * Byte accounting convention
 * --------------------------
 * Every tuple size passed to this module INCLUDES the ItemIdData line
 * pointer (sizeof(ItemIdData) == 4).  page_capacity is the raw space
 * between pd_lower and pd_upper of a freshly PageInit'ed HNSW page,
 * i.e. BLCKSZ - MAXALIGN(SizeOfPageHeaderData) -
 * MAXALIGN(sizeof(HnswPageOpaqueData)).  With this convention a page
 * fits a set of tuples iff
 *
 *     sum(size[i]) <= page_capacity
 *
 * which is exactly PostgreSQL's PageAddItem gate (PageGetFreeSpace
 * reserves one line pointer for the next item).
 */

#ifndef ATLPACK_H
#define ATLPACK_H

#include <stddef.h>
#include <stdint.h>

/* Return codes */
#define ATL_OK			0
#define ATL_ERR_INVALID	1
#define ATL_ERR_NOMEM	2
#define ATL_ERR_INTERNAL 3

/*
 * Allocator used for every allocation this module makes.  Pass a NULL
 * AtlAllocator pointer (or NULL function pointers) to use malloc/free;
 * the PostgreSQL glue passes palloc/pfree.  Allocations made by
 * atl_pack() are either returned through AtlPackResult (and must be
 * released with atl_pack_result_free()) or freed before return.
 */
typedef struct AtlAllocator
{
	void	   *(*alloc) (void *ctx, size_t size);
	void	   (*free) (void *ctx, void *ptr);
	void	   *ctx;
}			AtlAllocator;

/*
 * Read-only view over the affinity data for one tuple universe.
 *
 * weight(id)          -- total affinity mass of a row (seed ordering)
 * begin(id)           -- make row id current for lookup() calls
 * lookup(partner)     -- affinity between the current row and partner,
 *                        0.0f when the pair is not retained
 * topk(id, out, max)  -- copy up to max partner IDs of row id into out,
 *                        highest affinity first; returns the count
 * random(ctx)         -- uniform [0,1), used only for softmax seed
 *                        selection (may be NULL when seed_softmax == 0)
 *
 * The callbacks must not longjmp/reenter the packing engine.  The
 * PostgreSQL implementation reads the bounded Space-Saving counters
 * with a small constant-size memo; the unit test uses explicit arrays.
 */
typedef struct AtlRowView
{
	float		(*weight) (void *ctx, uint32_t id);
	void		(*begin) (void *ctx, uint32_t id);
	float		(*lookup) (void *ctx, uint32_t partner);
	int			(*topk) (void *ctx, uint32_t id, uint32_t *out, int max);
	double		(*random) (void *ctx);
	void	   *ctx;
}			AtlRowView;

typedef struct AtlPackOptions
{
	uint32_t	n_tuples;		/* tuple universe size */
	const size_t *tuple_sizes;	/* n_tuples sizes, line pointer included */
	size_t		page_capacity;	/* usable bytes per fresh HNSW page */
	int			seed_softmax;	/* 0 = deterministic max-weight seeds */
	int			refine_iterations;	/* 0 = skip refinement */
	int			top_affinity;	/* K: partners considered by refinement */
}			AtlPackOptions;

typedef struct AtlPackResult
{
	uint32_t   *order;			/* page-major write order, n_tuples long */
	int32_t    *page_assignment;	/* tuple id -> packed page id */
	uint32_t   *page_start;		/* n_pages entries: first order position */
	size_t	   *page_used;		/* n_pages entries: bytes used */
	uint32_t	n_pages;
	uint32_t	n_tuples;
	uint32_t	n_refine_moves; /* moves performed by the last refinement pass */
	int			refine_rounds;	/* refinement iterations actually run */
}			AtlPackResult;

/*
 * Pack n_tuples into byte-capacity pages.
 *
 * Greedy seed-and-grow over the affinity view, optional BNF-style
 * single-tuple refinement, adjacent-page coalescing, then flattening
 * into a page-major write order.  On ATL_OK the result is guaranteed to
 * be a permutation of [0, n_tuples) with every page within
 * page_capacity.  On error, *out is zeroed and nothing needs freeing.
 */
extern int	atl_pack(const AtlAllocator *alloc, const AtlRowView *rv,
					 const AtlPackOptions *opts, AtlPackResult *out,
					 char *errbuf, size_t errlen);

/* Release all arrays in a result (safe on a zeroed result). */
extern void atl_pack_result_free(const AtlAllocator *alloc,
								 AtlPackResult *res);

/*
 * Replay the byte-based page fill over a write order (no affinity).
 *
 * Returns the page count, or -1 on invalid input.  When page_start /
 * page_count / page_used are non-NULL they are filled with at most
 * max_pages entries; if more pages are needed the function returns -1.
 * Pass all three output pointers as NULL for a sizing pass.
 */
extern int	atl_plan_pages(const size_t *tuple_sizes, const uint32_t *order,
						   uint32_t n_tuples, size_t page_capacity,
						   uint32_t *page_start, uint32_t *page_count,
						   size_t *page_used, int max_pages);

/*
 * Size-neutral page assembly.
 *
 * atl_pack() decides which tuples share a page (the affinity groups);
 * atl_assemble() decides which physical page each group goes to, so
 * that the whole layout occupies exactly target_pages pages (the page
 * count of the layout being replaced).  Groups stay whole unless the
 * free tuples cannot fill the pages; see atlpack.c for the steps.
 *
 * pack_order / pack_page_start / n_pack_pages are the order, page_start
 * and n_pages fields of an AtlPackResult.  A tuple is "free" when its
 * row weight is 0, i.e. it has no affinity to anything.
 */
typedef struct AtlAssembleOptions
{
	uint32_t	n_tuples;
	const size_t *tuple_sizes;	/* n_tuples sizes, line pointer included */
	size_t		page_capacity;	/* usable bytes per fresh HNSW page */
	const uint32_t *pack_order;	/* atl_pack() write order */
	const uint32_t *pack_page_start;	/* atl_pack() page starts */
	uint32_t	n_pack_pages;	/* atl_pack() page count */
	uint32_t	target_pages;	/* page count the layout must have */
}			AtlAssembleOptions;

typedef struct AtlAssembleResult
{
	uint32_t   *order;			/* final write order, n_tuples long */
	int32_t    *page_assignment;	/* tuple id -> final page */
	uint32_t   *page_start;		/* n_pages entries: first order position */
	size_t	   *page_used;		/* n_pages entries: bytes used */
	uint32_t	n_pages;			/* == target_pages */
	uint32_t	n_tuples;
	uint32_t	n_groups;		/* affinity groups found in the packing */
	uint32_t	n_free;			/* tuples without any affinity */
	uint32_t	n_splits;		/* groups peeled to reach the budget (lossy) */
	uint32_t	n_resplits;		/* pages re-split at piece boundaries (lossless) */
	uint32_t	n_evictions;	/* weakest members moved to a page of their own (lossy) */
	uint32_t	n_underfilled;	/* pages closed below the budget */
	size_t		budget;			/* per-page byte budget of the plan */
}			AtlAssembleResult;

/*
 * Turn a packing into a page plan with exactly target_pages pages.
 * Needs rv->weight / rv->begin / rv->lookup.  On ATL_OK the result is a
 * permutation of [0, n_tuples) with every page within page_capacity and
 * n_pages == target_pages; on error *out is zeroed and nothing needs
 * freeing.
 */
extern int	atl_assemble(const AtlAllocator *alloc, const AtlRowView *rv,
						 const AtlAssembleOptions *opts,
						 AtlAssembleResult *out,
						 char *errbuf, size_t errlen);

/* Release all arrays in a result (safe on a zeroed result). */
extern void atl_assemble_result_free(const AtlAllocator *alloc,
									 AtlAssembleResult *res);

/*
 * LS(P) = (1/2) * sum over tuples t of sum over t's retained top-K
 * partners u that share t's page of A(t,u).  This mirrors the ATL
 * locality score and costs O(n * K) row lookups.  Returns 0 for
 * degenerate input.
 */
extern float atl_locality_score(const AtlRowView *rv,
								const int32_t *page_assignment,
								uint32_t n_tuples, int top_affinity);

#endif							/* ATLPACK_H */
