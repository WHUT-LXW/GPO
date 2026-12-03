/*
 * atlpack.c -- ATL (Affinity-aware Tuple Layout) packing core
 *
 * No PostgreSQL dependencies.  See atlpack.h for the byte accounting
 * convention and the row-view contract.
 */

#include "atlpack.h"

#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ATL_NO_POSITION UINT32_MAX

/* ----------------------------------------------------------------
 * Allocation / error helpers
 * ---------------------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 4, 5)))
#endif
static int
AtlError(char *errbuf, size_t errlen, int code, const char *fmt,...)
{
	if (errbuf != NULL && errlen > 0)
	{
		va_list		ap;

		va_start(ap, fmt);
		vsnprintf(errbuf, errlen, fmt, ap);
		va_end(ap);
	}

	return code;
}

static void *
AtlAlloc(const AtlAllocator *alloc, size_t size)
{
	if (size == 0)
		size = 1;

	if (alloc != NULL && alloc->alloc != NULL)
		return alloc->alloc(alloc->ctx, size);

	return malloc(size);
}

static void
AtlFree(const AtlAllocator *alloc, void *ptr)
{
	if (ptr == NULL)
		return;

	if (alloc != NULL && alloc->free != NULL)
		alloc->free(alloc->ctx, ptr);
	else
		free(ptr);
}

static uint32_t
AtlMinU32(uint32_t a, uint32_t b)
{
	return a < b ? a : b;
}

/* ----------------------------------------------------------------
 * A packed page under construction
 * ---------------------------------------------------------------- */

typedef struct AtlBuildPage
{
	uint32_t	n_tuples;
	uint32_t	capacity;		/* allocated slots in tuple_ids */
	uint32_t   *tuple_ids;
	size_t		used_bytes;		/* sum of tuple sizes (line pointers included) */
}			AtlBuildPage;

static int
AtlPageReserve(const AtlAllocator *alloc, AtlBuildPage *page,
			   uint32_t needed)
{
	uint32_t	new_capacity;
	uint32_t   *ids;

	if (needed <= page->capacity)
		return ATL_OK;

	new_capacity = page->capacity > 0 ? page->capacity : 8;
	while (new_capacity < needed)
	{
		if (new_capacity > UINT32_MAX / 2)
			return ATL_ERR_INTERNAL;
		new_capacity *= 2;
	}

	ids = (uint32_t *) AtlAlloc(alloc, (size_t) new_capacity * sizeof(uint32_t));
	if (ids == NULL)
		return ATL_ERR_NOMEM;

	if (page->tuple_ids != NULL)
	{
		memcpy(ids, page->tuple_ids,
			   (size_t) page->n_tuples * sizeof(uint32_t));
		AtlFree(alloc, page->tuple_ids);
	}

	page->tuple_ids = ids;
	page->capacity = new_capacity;
	return ATL_OK;
}

static int
AtlPageCanFit(const AtlBuildPage *page, size_t tuple_size,
			  size_t page_capacity)
{
	if (tuple_size > page_capacity)
		return 0;
	if (page->used_bytes > page_capacity)
		return 0;

	return tuple_size <= page_capacity - page->used_bytes;
}

static int
AtlPageAdd(const AtlAllocator *alloc, AtlBuildPage *page, uint32_t tuple_id,
		   size_t tuple_size, size_t page_capacity)
{
	int			rc;

	if (!AtlPageCanFit(page, tuple_size, page_capacity))
		return ATL_ERR_INTERNAL;

	rc = AtlPageReserve(alloc, page, page->n_tuples + 1);
	if (rc != ATL_OK)
		return rc;

	page->tuple_ids[page->n_tuples++] = tuple_id;
	page->used_bytes += tuple_size;
	return ATL_OK;
}

static void
AtlPageRemove(AtlBuildPage *page, uint32_t tuple_id, size_t tuple_size)
{
	for (uint32_t i = 0; i < page->n_tuples; i++)
	{
		if (page->tuple_ids[i] == tuple_id)
		{
			if (i + 1 < page->n_tuples)
				memmove(&page->tuple_ids[i], &page->tuple_ids[i + 1],
						(size_t) (page->n_tuples - i - 1) * sizeof(uint32_t));
			page->n_tuples--;
			/* Guard against corrupted accounting in a caller bug */
			if (page->used_bytes >= tuple_size)
				page->used_bytes -= tuple_size;
			else
				page->used_bytes = 0;
			return;
		}
	}
}

/* ----------------------------------------------------------------
 * Tuple ordering by weight
 * ---------------------------------------------------------------- */

typedef struct AtlWeightedTuple
{
	uint32_t	tuple_id;
	float		weight;
}			AtlWeightedTuple;

/* Weight descending; tuple id ascending as a deterministic tie-break
 * (qsort is not stable, so without the id tie-break equal-weight runs
 * could permute between runs of the same build). */
static int
AtlCompareWeightedDesc(const void *a, const void *b)
{
	const AtlWeightedTuple *wa = (const AtlWeightedTuple *) a;
	const AtlWeightedTuple *wb = (const AtlWeightedTuple *) b;

	if (wa->weight > wb->weight)
		return -1;
	if (wa->weight < wb->weight)
		return 1;
	if (wa->tuple_id < wb->tuple_id)
		return -1;
	if (wa->tuple_id > wb->tuple_id)
		return 1;
	return 0;
}

/* ----------------------------------------------------------------
 * Softmax seed sampling (same shape as the ATL Phase 3 helper, with
 * a max-subtraction to keep expf() finite for large affinity sums)
 * ---------------------------------------------------------------- */

static uint32_t
AtlSoftmaxSeed(const AtlAllocator *alloc, const AtlRowView *rv,
			   const AtlWeightedTuple *candidates, uint32_t n_cand)
{
	float	   *probs;
	float		total = 0.0f;
	float		r;
	float		accum = 0.0f;
	float		max_weight;
	uint32_t	selected;
	double		u;

	if (n_cand <= 1 || rv->random == NULL)
		return 0;

	probs = (float *) AtlAlloc(alloc, (size_t) n_cand * sizeof(float));
	if (probs == NULL)
		return 0;

	max_weight = candidates[0].weight;
	for (uint32_t i = 1; i < n_cand; i++)
	{
		if (candidates[i].weight > max_weight)
			max_weight = candidates[i].weight;
	}

	for (uint32_t i = 0; i < n_cand; i++)
	{
		probs[i] = expf(candidates[i].weight - max_weight);
		total += probs[i];
	}

	u = rv->random(rv->ctx);
	if (!(u >= 0.0))
		u = 0.0;
	if (u >= 1.0)
		u = 1.0 - 1e-9;

	if (!(total > 0.0f) || !isfinite(total))
	{
		AtlFree(alloc, probs);
		return (uint32_t) (u * (double) n_cand);
	}

	r = (float) (u * (double) total);
	selected = n_cand - 1;
	for (uint32_t i = 0; i < n_cand; i++)
	{
		accum += probs[i];
		if (r <= accum)
		{
			selected = i;
			break;
		}
	}

	AtlFree(alloc, probs);
	return selected;
}

/* ----------------------------------------------------------------
 * Grow one page with the best-fitting unplaced candidate.
 *
 * `head`/`tail` are the unplaced list head/tail, updated in place.
 * ---------------------------------------------------------------- */
static int
AtlGrowPage(const AtlAllocator *alloc, const AtlRowView *rv,
			const AtlPackOptions *opts, const size_t *tuple_sizes,
			int nominal_K, AtlBuildPage *page,
			const AtlWeightedTuple *sorted,
			uint32_t *next, uint32_t *prev, uint32_t *tuple_positions,
			uint32_t *head, uint32_t *tail, int *unplaced_count,
			char *errbuf, size_t errlen)
{
	while (*unplaced_count > 0)
	{
		int			base_limit = nominal_K;
		int			sqrt_limit = (int) sqrt((double) *unplaced_count);
		int64_t		ten_k = (int64_t) 10 * nominal_K;
		uint32_t	limit;
		uint32_t	position;
		uint32_t	scanned = 0;
		uint32_t	best_position = ATL_NO_POSITION;
		float		best_score = 0.0f;

		if (sqrt_limit > base_limit)
			base_limit = sqrt_limit;
		limit = (uint32_t) (ten_k < (int64_t) base_limit
						   ? ten_k : (int64_t) base_limit);
		if (limit == 0)
			limit = 1;

		position = *head;
		while (position != ATL_NO_POSITION && scanned < limit)
		{
			uint32_t	cand_position = position;
			uint32_t	cand_id = sorted[cand_position].tuple_id;

			position = next[cand_position];
			scanned++;

			if (best_score > 0.0f && sorted[cand_position].weight == 0.0f)
				continue;
			if (!AtlPageCanFit(page, tuple_sizes[cand_id],
							   opts->page_capacity))
				continue;

			{
				/* volatile keeps the summation sequential under
				 * -fassociative-math, so packing decisions are stable */
				volatile float score = 0.0f;

				rv->begin(rv->ctx, cand_id);
				for (uint32_t m = 0; m < page->n_tuples; m++)
					score = score + rv->lookup(rv->ctx, page->tuple_ids[m]);

				if (score > best_score)
				{
					best_score = score;
					best_position = cand_position;
				}
			}
		}

		if (best_position == ATL_NO_POSITION)
			break;

		{
			uint32_t	cand_id = sorted[best_position].tuple_id;
			uint32_t	p = prev[best_position];
			uint32_t	q = next[best_position];
			int			rc;

			rc = AtlPageAdd(alloc, page, cand_id, tuple_sizes[cand_id],
							opts->page_capacity);
			if (rc != ATL_OK)
				return AtlError(errbuf, errlen, rc,
								"atl_pack: cannot add tuple %u to page", cand_id);

			if (p != ATL_NO_POSITION)
				next[p] = q;
			else
				*head = q;
			if (q != ATL_NO_POSITION)
				prev[q] = p;
			else
				*tail = p;
			tuple_positions[cand_id] = ATL_NO_POSITION;
			(*unplaced_count)--;
		}
	}

	return ATL_OK;
}

/* ----------------------------------------------------------------
 * atl_pack
 * ---------------------------------------------------------------- */

int
atl_pack(const AtlAllocator *alloc, const AtlRowView *rv,
		 const AtlPackOptions *opts, AtlPackResult *out,
		 char *errbuf, size_t errlen)
{
	AtlWeightedTuple *sorted = NULL;
	uint32_t   *next = NULL;
	uint32_t   *prev = NULL;
	uint32_t   *tuple_positions = NULL;
	int32_t    *page_assignment = NULL;
	AtlBuildPage *pages = NULL;
	uint32_t	pages_capacity = 0;
	uint32_t	n_pages = 0;
	uint32_t	n = (opts != NULL) ? opts->n_tuples : 0;
	int			rc = ATL_OK;
	uint32_t	head = ATL_NO_POSITION;
	uint32_t	tail = ATL_NO_POSITION;
	int			unplaced_count = 0;
	size_t		total_bytes = 0;
	int			nominal_K;
	uint32_t   *order = NULL;
	uint32_t   *page_start = NULL;
	size_t	   *page_used = NULL;
	uint32_t	n_refine_moves = 0;
	int			refine_rounds = 0;

	if (out != NULL)
		memset(out, 0, sizeof(*out));

	if (opts == NULL || rv == NULL || out == NULL ||
		opts->tuple_sizes == NULL || opts->page_capacity == 0 ||
		rv->weight == NULL || rv->begin == NULL || rv->lookup == NULL)
		return AtlError(errbuf, errlen, ATL_ERR_INVALID,
						"atl_pack: missing options, row view or page capacity");

	if (n == 0)
		return ATL_OK;

	if (n >= ATL_NO_POSITION)
		return AtlError(errbuf, errlen, ATL_ERR_INVALID,
						"atl_pack: too many tuples (%u)", n);

	if (opts->seed_softmax > 0 && rv->random == NULL)
		return AtlError(errbuf, errlen, ATL_ERR_INVALID,
						"atl_pack: softmax seeding needs a random callback");

	for (uint32_t i = 0; i < n; i++)
	{
		size_t		size = opts->tuple_sizes[i];

		if (size == 0 || size > opts->page_capacity)
			return AtlError(errbuf, errlen, ATL_ERR_INVALID,
							"atl_pack: tuple %u size %zu does not fit page capacity %zu",
							i, size, opts->page_capacity);
		if (total_bytes > SIZE_MAX - size)
			return AtlError(errbuf, errlen, ATL_ERR_INVALID,
							"atl_pack: total tuple bytes overflow");
		total_bytes += size;
	}

	nominal_K = (int) ((double) opts->page_capacity * (double) n /
					   (double) total_bytes);
	if (nominal_K < 1)
		nominal_K = 1;
	if ((uint32_t) nominal_K > n)
		nominal_K = (int) n;

	if (n > UINT32_MAX / 4)
		return AtlError(errbuf, errlen, ATL_ERR_NOMEM,
						"atl_pack: tuple universe too large (%u)", n);

	sorted = (AtlWeightedTuple *) AtlAlloc(alloc, (size_t) n * sizeof(AtlWeightedTuple));
	next = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	prev = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	tuple_positions = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	page_assignment = (int32_t *) AtlAlloc(alloc, (size_t) n * sizeof(int32_t));
	pages_capacity = 64;
	pages = (AtlBuildPage *) AtlAlloc(alloc, (size_t) pages_capacity * sizeof(AtlBuildPage));

	/* Zero immediately: the cleanup path walks the whole capacity even
	 * when a later workspace allocation fails. */
	if (pages != NULL)
		memset(pages, 0, (size_t) pages_capacity * sizeof(AtlBuildPage));

	if (sorted == NULL || next == NULL || prev == NULL ||
		tuple_positions == NULL || page_assignment == NULL || pages == NULL)
	{
		rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
					  "atl_pack: out of memory for workspace");
		goto cleanup;
	}

	for (uint32_t i = 0; i < n; i++)
	{
		sorted[i].tuple_id = i;
		sorted[i].weight = rv->weight(rv->ctx, i);
		page_assignment[i] = -1;
	}
	qsort(sorted, n, sizeof(AtlWeightedTuple), AtlCompareWeightedDesc);

	for (uint32_t i = 0; i < n; i++)
	{
		prev[i] = (i == 0) ? ATL_NO_POSITION : i - 1;
		next[i] = (i + 1 == n) ? ATL_NO_POSITION : i + 1;
		tuple_positions[sorted[i].tuple_id] = i;
	}
	head = 0;
	tail = n - 1;
	unplaced_count = (int) n;

	while (unplaced_count > 0)
	{
		AtlBuildPage *page;
		uint32_t	seed_id;

		/* All remaining rows have no positive affinity.  Any order is
		 * equivalent, so fill pages greedily in the current (sorted)
		 * list order instead of making one page per tuple: that keeps
		 * the transient page array O(n / tuples_per_page) instead of
		 * O(n) for the degenerate no-affinity case. */
		if (sorted[head].weight <= 0.0f)
		{
			AtlBuildPage *zpage = NULL;
			uint32_t	pos = head;

			while (pos != ATL_NO_POSITION)
			{
				uint32_t	next_pos = next[pos];
				uint32_t	id = sorted[pos].tuple_id;
				size_t		size = opts->tuple_sizes[id];
				uint32_t	p = prev[pos];
				uint32_t	q = next[pos];

				if (zpage == NULL ||
					!AtlPageCanFit(zpage, size, opts->page_capacity))
				{
					if (n_pages >= pages_capacity)
					{
						uint32_t	new_capacity = pages_capacity * 2;
						AtlBuildPage *new_pages;

						if (new_capacity <= pages_capacity)
						{
							rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
										  "atl_pack: too many pages");
							goto cleanup;
						}
						new_pages = (AtlBuildPage *)
							AtlAlloc(alloc, (size_t) new_capacity * sizeof(AtlBuildPage));
						if (new_pages == NULL)
						{
							rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
										  "atl_pack: out of memory for pages");
							goto cleanup;
						}
						memcpy(new_pages, pages,
							   (size_t) pages_capacity * sizeof(AtlBuildPage));
						memset(new_pages + pages_capacity, 0,
							   (size_t) (new_capacity - pages_capacity) * sizeof(AtlBuildPage));
						AtlFree(alloc, pages);
						pages = new_pages;
						pages_capacity = new_capacity;
					}

					zpage = &pages[n_pages];
					memset(zpage, 0, sizeof(*zpage));
					n_pages++;
				}

				rc = AtlPageAdd(alloc, zpage, id, size, opts->page_capacity);
				if (rc != ATL_OK)
				{
					AtlError(errbuf, errlen, rc,
							 "atl_pack: cannot place tuple %u on a zero-affinity page",
							 id);
					goto cleanup;
				}
				page_assignment[id] = (int32_t) (n_pages - 1);

				if (p != ATL_NO_POSITION)
					next[p] = q;
				else
					head = q;
				if (q != ATL_NO_POSITION)
					prev[q] = p;
				else
					tail = p;
				tuple_positions[id] = ATL_NO_POSITION;
				unplaced_count--;

				pos = next_pos;
			}
			break;
		}

		/* Seed selection */
		if (opts->seed_softmax > 0 && unplaced_count > 1)
		{
			AtlWeightedTuple candidates[128];
			uint32_t	limit = AtlMinU32((uint32_t) opts->seed_softmax,
										   (uint32_t) unplaced_count);
			uint32_t	position = head;
			uint32_t	chosen;

			if (limit > sizeof(candidates) / sizeof(candidates[0]))
				limit = sizeof(candidates) / sizeof(candidates[0]);

			for (uint32_t i = 0; i < limit; i++)
			{
				candidates[i] = sorted[position];
				position = next[position];
			}
			chosen = AtlSoftmaxSeed(alloc, rv, candidates, limit);
			seed_id = candidates[chosen].tuple_id;
		}
		else
		{
			if (head == ATL_NO_POSITION)
				break;
			seed_id = sorted[head].tuple_id;
		}

		if (n_pages >= pages_capacity)
		{
			uint32_t	new_capacity = pages_capacity * 2;
			AtlBuildPage *new_pages;

			if (new_capacity <= pages_capacity)
			{
				rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
							  "atl_pack: too many pages");
				goto cleanup;
			}
			new_pages = (AtlBuildPage *)
				AtlAlloc(alloc, (size_t) new_capacity * sizeof(AtlBuildPage));
			if (new_pages == NULL)
			{
				rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
							  "atl_pack: out of memory for pages");
				goto cleanup;
			}
			memcpy(new_pages, pages,
				   (size_t) pages_capacity * sizeof(AtlBuildPage));
			memset(new_pages + pages_capacity, 0,
				   (size_t) (new_capacity - pages_capacity) * sizeof(AtlBuildPage));
			AtlFree(alloc, pages);
			pages = new_pages;
			pages_capacity = new_capacity;
		}

		page = &pages[n_pages];
		memset(page, 0, sizeof(*page));

		{
			uint32_t	pos = tuple_positions[seed_id];
			uint32_t	p = prev[pos];
			uint32_t	q = next[pos];

			if (p != ATL_NO_POSITION)
				next[p] = q;
			else
				head = q;
			if (q != ATL_NO_POSITION)
				prev[q] = p;
			else
				tail = p;
			tuple_positions[seed_id] = ATL_NO_POSITION;
			unplaced_count--;
		}

		rc = AtlPageAdd(alloc, page, seed_id, opts->tuple_sizes[seed_id],
						opts->page_capacity);
		if (rc != ATL_OK)
		{
			AtlError(errbuf, errlen, rc,
					 "atl_pack: cannot place seed tuple %u", seed_id);
			goto cleanup;
		}

		rc = AtlGrowPage(alloc, rv, opts, opts->tuple_sizes, nominal_K,
						 page, sorted, next, prev, tuple_positions,
						 &head, &tail, &unplaced_count, errbuf, errlen);
		if (rc != ATL_OK)
			goto cleanup;

		for (uint32_t m = 0; m < page->n_tuples; m++)
			page_assignment[page->tuple_ids[m]] = (int32_t) n_pages;
		n_pages++;
	}

	/* ------------------------------------------------------------
	 * Refinement: single-tuple moves toward pages holding more of
	 * the tuple's top-K partners, under the same byte capacity.
	 * ------------------------------------------------------------ */
	if (opts->refine_iterations > 0 && opts->top_affinity > 0 &&
		rv->topk != NULL && n_pages > 0)
	{
		uint32_t   *seen = (uint32_t *) AtlAlloc(alloc,
												 (size_t) n_pages * sizeof(uint32_t));
		uint32_t   *partners = (uint32_t *) AtlAlloc(alloc,
													 (size_t) opts->top_affinity * sizeof(uint32_t));

		if (seen == NULL || partners == NULL)
		{
			rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
						  "atl_pack: out of memory for refinement");
			goto cleanup;
		}
		memset(seen, 0, (size_t) n_pages * sizeof(uint32_t));

		for (int iter = 0; iter < opts->refine_iterations; iter++)
		{
			uint32_t	gen = 1;
			uint32_t	moves = 0;

			for (uint32_t t = 0; t < n; t++)
			{
				int32_t		current_page = page_assignment[t];
				AtlBuildPage *cur_page;
				int32_t		best_page;
				volatile float current_score = 0.0f;
				float		best_gain = 0.0f;
				int			n_partners;

				if (current_page < 0 || (uint32_t) current_page >= n_pages)
					continue;

				cur_page = &pages[current_page];

				{
					bool		found = false;

					for (uint32_t m = 0; m < cur_page->n_tuples; m++)
					{
						if (cur_page->tuple_ids[m] == t)
						{
							found = true;
							break;
						}
					}
					if (!found)
						continue;
				}

				rv->begin(rv->ctx, t);
				for (uint32_t m = 0; m < cur_page->n_tuples; m++)
				{
					uint32_t	u = cur_page->tuple_ids[m];

					if (u != t)
						current_score += rv->lookup(rv->ctx, u);
				}

				best_page = current_page;

				n_partners = rv->topk(rv->ctx, t, partners,
									  opts->top_affinity);
				for (int k = 0; k < n_partners; k++)
				{
					uint32_t	partner = partners[k];
					int32_t		candidate_page;

					if (partner >= n)
						continue;
					candidate_page = page_assignment[partner];
					if (candidate_page < 0 ||
						candidate_page == current_page ||
						(uint32_t) candidate_page >= n_pages)
						continue;
					if (seen[candidate_page] == gen)
						continue;
					seen[candidate_page] = gen;

					if (!AtlPageCanFit(&pages[candidate_page],
									   opts->tuple_sizes[t],
									   opts->page_capacity))
						continue;

					{
						AtlBuildPage *cand_page = &pages[candidate_page];
						volatile float new_score = 0.0f;
						float		gain;

						for (uint32_t m = 0; m < cand_page->n_tuples; m++)
							new_score = new_score + rv->lookup(rv->ctx, cand_page->tuple_ids[m]);

						gain = new_score - current_score;
						if (gain > best_gain)
						{
							best_gain = gain;
							best_page = candidate_page;
						}
					}
				}

				gen++;

				if (best_page != current_page)
				{
					AtlPageRemove(cur_page, t, opts->tuple_sizes[t]);
					rc = AtlPageAdd(alloc, &pages[best_page], t,
									opts->tuple_sizes[t], opts->page_capacity);
					if (rc != ATL_OK)
					{
						AtlError(errbuf, errlen, rc,
								 "atl_pack: cannot move tuple %u during refinement", t);
						AtlFree(alloc, seen);
						AtlFree(alloc, partners);
						goto cleanup;
					}
					page_assignment[t] = best_page;
					moves++;
				}
			}

			refine_rounds = iter + 1;
			n_refine_moves += moves;

			if (moves == 0)
				break;
		}

		AtlFree(alloc, seen);
		AtlFree(alloc, partners);
	}

	/* ------------------------------------------------------------
	 * Drop empty pages, then coalesce whole adjacent pages while the
	 * combined bytes still fit.  Merging complete groups preserves
	 * the packing decision and removes the space a page left unused
	 * when it stopped growing for lack of a positive candidate.
	 * ------------------------------------------------------------ */
	{
		uint32_t	write_page = 0;
		uint32_t	read_page;

		for (read_page = 0; read_page < n_pages; read_page++)
		{
			if (pages[read_page].n_tuples == 0)
			{
				AtlFree(alloc, pages[read_page].tuple_ids);
				pages[read_page].tuple_ids = NULL;
				continue;
			}
			if (write_page != read_page)
			{
				pages[write_page] = pages[read_page];
				pages[read_page].tuple_ids = NULL;
				for (uint32_t m = 0; m < pages[write_page].n_tuples; m++)
					page_assignment[pages[write_page].tuple_ids[m]] =
						(int32_t) write_page;
			}
			write_page++;
		}
		n_pages = write_page;

		if (n_pages > 1)
		{
			uint32_t	coalesced = 1;
			AtlBuildPage *target = &pages[0];

			for (uint32_t source_index = 1; source_index < n_pages; source_index++)
			{
				AtlBuildPage *source = &pages[source_index];

				if (target->used_bytes <= opts->page_capacity &&
					source->used_bytes <= opts->page_capacity - target->used_bytes)
				{
					uint32_t	base = target->n_tuples;

					rc = AtlPageReserve(alloc, target,
										target->n_tuples + source->n_tuples);
					if (rc != ATL_OK)
					{
						AtlError(errbuf, errlen, rc,
								 "atl_pack: cannot merge adjacent pages");
						goto cleanup;
					}
					memcpy(&target->tuple_ids[base], source->tuple_ids,
						   (size_t) source->n_tuples * sizeof(uint32_t));
					target->n_tuples += source->n_tuples;
					target->used_bytes += source->used_bytes;
					for (uint32_t m = base; m < target->n_tuples; m++)
						page_assignment[target->tuple_ids[m]] =
							(int32_t) (coalesced - 1);
					AtlFree(alloc, source->tuple_ids);
					source->tuple_ids = NULL;
					source->n_tuples = 0;
				}
				else
				{
					if (coalesced != source_index)
					{
						pages[coalesced] = *source;
						source->tuple_ids = NULL;
					}
					for (uint32_t m = 0; m < pages[coalesced].n_tuples; m++)
						page_assignment[pages[coalesced].tuple_ids[m]] =
							(int32_t) coalesced;
					target = &pages[coalesced];
					coalesced++;
				}
			}
			n_pages = coalesced;
		}
	}

	/* ------------------------------------------------------------
	 * Flatten to the page-major write order.
	 * ------------------------------------------------------------ */
	order = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	page_start = (uint32_t *) AtlAlloc(alloc, (size_t) n_pages * sizeof(uint32_t));
	page_used = (size_t *) AtlAlloc(alloc, (size_t) n_pages * sizeof(size_t));

	if (order == NULL || (n_pages > 0 && (page_start == NULL || page_used == NULL)))
	{
		rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
					  "atl_pack: out of memory for flattened order");
		goto cleanup;
	}

	{
		uint32_t	idx = 0;

		for (uint32_t p = 0; p < n_pages; p++)
		{
			page_start[p] = idx;
			page_used[p] = pages[p].used_bytes;
			for (uint32_t m = 0; m < pages[p].n_tuples; m++)
				order[idx++] = pages[p].tuple_ids[m];
		}

		if (idx != n)
		{
			rc = AtlError(errbuf, errlen, ATL_ERR_INTERNAL,
						  "atl_pack: packed %u of %u tuples", idx, n);
			goto cleanup;
		}
	}

	/* ------------------------------------------------------------
	 * Final invariant check: a permutation, every page within its
	 * byte capacity, and page_used consistent with the order.
	 * ------------------------------------------------------------ */
	{
		uint8_t    *seen = (uint8_t *) AtlAlloc(alloc, (size_t) n);
		size_t		recomputed;

		if (seen == NULL)
		{
			rc = AtlError(errbuf, errlen, ATL_ERR_NOMEM,
						  "atl_pack: out of memory for validation");
			goto cleanup;
		}
		memset(seen, 0, (size_t) n);

		for (uint32_t i = 0; i < n; i++)
		{
			uint32_t	id = order[i];

			if (id >= n || seen[id])
			{
				AtlFree(alloc, seen);
				rc = AtlError(errbuf, errlen, ATL_ERR_INTERNAL,
							  "atl_pack: write order is not a permutation at position %u",
							  i);
				goto cleanup;
			}
			seen[id] = 1;
		}
		AtlFree(alloc, seen);

		for (uint32_t p = 0; p < n_pages; p++)
		{
			uint32_t	end = (p + 1 < n_pages) ? page_start[p + 1] : n;

			recomputed = 0;
			for (uint32_t i = page_start[p]; i < end; i++)
			{
				uint32_t	id = order[i];

				if (page_assignment[id] != (int32_t) p)
				{
					rc = AtlError(errbuf, errlen, ATL_ERR_INTERNAL,
								  "atl_pack: page assignment mismatch for tuple %u", id);
					goto cleanup;
				}
				recomputed += opts->tuple_sizes[id];
			}
			if (recomputed != page_used[p] ||
				page_used[p] > opts->page_capacity)
			{
				rc = AtlError(errbuf, errlen, ATL_ERR_INTERNAL,
							  "atl_pack: page %u uses %zu bytes (recorded %zu, capacity %zu)",
							  p, recomputed, page_used[p], opts->page_capacity);
				goto cleanup;
			}
		}
	}

	out->order = order;
	out->page_assignment = page_assignment;
	out->page_start = page_start;
	out->page_used = page_used;
	out->n_pages = n_pages;
	out->n_tuples = n;
	out->n_refine_moves = n_refine_moves;
	out->refine_rounds = refine_rounds;

	order = NULL;
	page_assignment = NULL;
	page_start = NULL;
	page_used = NULL;
	rc = ATL_OK;

cleanup:
	if (sorted != NULL)
		AtlFree(alloc, sorted);
	if (next != NULL)
		AtlFree(alloc, next);
	if (prev != NULL)
		AtlFree(alloc, prev);
	if (tuple_positions != NULL)
		AtlFree(alloc, tuple_positions);
	if (page_assignment != NULL)
		AtlFree(alloc, page_assignment);
	if (order != NULL)
		AtlFree(alloc, order);
	if (page_start != NULL)
		AtlFree(alloc, page_start);
	if (page_used != NULL)
		AtlFree(alloc, page_used);

	if (pages != NULL)
	{
		for (uint32_t p = 0; p < pages_capacity; p++)
			AtlFree(alloc, pages[p].tuple_ids);
		AtlFree(alloc, pages);
	}

	if (rc != ATL_OK)
		memset(out, 0, sizeof(*out));

	return rc;
}

/* ----------------------------------------------------------------
 * Result release
 * ---------------------------------------------------------------- */

void
atl_pack_result_free(const AtlAllocator *alloc, AtlPackResult *res)
{
	if (res == NULL)
		return;

	AtlFree(alloc, res->order);
	AtlFree(alloc, res->page_assignment);
	AtlFree(alloc, res->page_start);
	AtlFree(alloc, res->page_used);
	memset(res, 0, sizeof(*res));
}

/* ----------------------------------------------------------------
 * Page fill replay
 * ---------------------------------------------------------------- */

int
atl_plan_pages(const size_t *tuple_sizes, const uint32_t *order,
			   uint32_t n_tuples, size_t page_capacity,
			   uint32_t *page_start, uint32_t *page_count,
			   size_t *page_used, int max_pages)
{
	int			p = -1;
	size_t		used = 0;

	if (tuple_sizes == NULL || page_capacity == 0 ||
		(n_tuples > 0 && order == NULL))
		return -1;

	for (uint32_t i = 0; i < n_tuples; i++)
	{
		uint32_t	id = order[i];
		size_t		size;

		if (id >= n_tuples)
			return -1;
		size = tuple_sizes[id];
		if (size == 0 || size > page_capacity)
			return -1;

		if (p < 0 || used > page_capacity - size)
		{
			p++;
			if (page_start != NULL || page_count != NULL || page_used != NULL)
			{
				if (p >= max_pages)
					return -1;
				if (page_start != NULL)
					page_start[p] = i;
				if (page_count != NULL)
					page_count[p] = 0;
				if (page_used != NULL)
					page_used[p] = 0;
			}
			used = 0;
		}

		used += size;
		if (page_count != NULL)
			page_count[p]++;
		if (page_used != NULL)
			page_used[p] += size;
	}

	return p + 1;
}

/* ----------------------------------------------------------------
 * Locality score
 * ---------------------------------------------------------------- */

float
atl_locality_score(const AtlRowView *rv, const int32_t *page_assignment,
				   uint32_t n_tuples, int top_affinity)
{
	float		total = 0.0f;
	uint32_t	partners[256];

	if (rv == NULL || rv->begin == NULL || rv->lookup == NULL ||
		rv->topk == NULL || page_assignment == NULL ||
		n_tuples == 0 || top_affinity <= 0)
		return 0.0f;

	if ((size_t) top_affinity > sizeof(partners) / sizeof(partners[0]))
		top_affinity = (int) (sizeof(partners) / sizeof(partners[0]));

	for (uint32_t t = 0; t < n_tuples; t++)
	{
		int			n_partners;
		int32_t		page = page_assignment[t];

		if (page < 0)
			continue;

		n_partners = rv->topk(rv->ctx, t, partners, top_affinity);
		rv->begin(rv->ctx, t);
		for (int k = 0; k < n_partners; k++)
		{
			uint32_t	partner = partners[k];

			if (partner < n_tuples && page_assignment[partner] == page)
				total += rv->lookup(rv->ctx, partner);
		}
	}

	/* Each pair was counted from both directions */
	return total / 2.0f;
}

/* ----------------------------------------------------------------
 * Size-neutral page assembly
 * ----------------------------------------------------------------
 *
 * atl_pack() decides which tuples share a page (the affinity groups).
 * atl_assemble() decides which physical page each group goes to, so
 * that the whole layout occupies exactly target_pages pages:
 *
 *   1. a group is placed whole, in packing order; a page is closed at
 *      a group boundary once it holds at least `budget` bytes;
 *   2. when the next group does not fit, the page is topped up with
 *      free tuples (rows with no affinity to any co-grouped tuple);
 *   3. the remaining free tuples are appended, `budget` bytes per page;
 *   4. the budget is the smallest value in [ceil(T / target), capacity]
 *      whose plan needs at most target pages.  A plan with fewer pages
 *      is re-split at piece boundaries (lossless) and, only when no
 *      such boundary is left, by moving the weakest member of a page
 *      onto a page of its own;
 *   5. when the free tuples cannot fill the pages (step 2 runs dry),
 *      the page is topped up by peeling the least connected members of
 *      the next group until it reaches the budget.  That is the only
 *      step that separates affinity partners by design; it is counted
 *      in n_splits.  A plan with more than target pages (tuple
 *      granularity) has the last page's tuples moved into the slack of
 *      earlier pages.
 *
 * Every step is deterministic: no randomness, ties break on tuple
 * order, and float sums are accumulated sequentially.
 */

#define ATL_ASM_NONE	UINT32_MAX

/* piece_head[] values */
#define ATL_ASM_MID		0	/* continues the previous tuple's piece */
#define ATL_ASM_HEAD	1	/* first tuple of a piece */

typedef struct AtlAsmCtx
{
	const AtlRowView *rv;
	const size_t *sizes;
	size_t		capacity;
	uint32_t	n;
	uint32_t	target;

	/* affinity groups in packing order */
	uint32_t   *members;		/* group members, page-major */
	uint32_t   *group_off;		/* n_groups + 1 entries into members */
	uint32_t	n_groups;

	/* free tuples bucketed by size, largest size first */
	uint32_t   *free_ids;
	uint32_t   *bucket_lo;		/* n_sizes + 1 entries */
	uint32_t   *bucket_pos;		/* next untaken index per bucket */
	int32_t    *bucket_next;	/* skip pointer over exhausted buckets, toward
								 * smaller sizes; n_sizes = none left */
	size_t	   *bucket_size;
	uint32_t	n_sizes;
	uint32_t	n_free;

	size_t		total_bytes;
}			AtlAsmCtx;

typedef struct AtlAsmPage
{
	uint32_t	head;			/* buffer positions, ATL_ASM_NONE if empty */
	uint32_t	tail;
	uint32_t	n_live;
	uint32_t	n_pieces;
	size_t		used;
}			AtlAsmPage;

typedef struct AtlAsmBuild
{
	AtlAsmCtx  *ctx;
	const AtlAllocator *alloc;
	int			emit;			/* 1: keep the per-page tuple lists */

	/* placed tuples; every page is a linked list of buffer positions */
	uint32_t   *buf;
	uint32_t   *next;
	uint8_t	   *piece_head;
	uint32_t	buf_len;
	uint32_t	buf_cap;

	AtlAsmPage *pages;
	uint32_t	n_pages;
	uint32_t	pages_cap;

	/* page under construction */
	uint32_t	cur_len;
	uint32_t	cur_pieces;
	uint32_t	cur_head;
	uint32_t	cur_tail;
	size_t		cur_used;

	/* statistics of the last build */
	uint32_t	n_underfilled;
	uint32_t	n_splits;
	uint32_t	n_resplits;
	uint32_t	n_evictions;

	/* per-group working copy and peel scratch */
	uint32_t   *gmem;
	uint32_t	gmem_cap;
	uint32_t	peel_placed;	/* members peeled onto the current page */
	uint8_t	   *peel_done;
	float	   *peel_loss;
	float	   *peel_mat;
}			AtlAsmBuild;

static void
AsmFreeCtx(const AtlAllocator *alloc, AtlAsmCtx *ctx)
{
	AtlFree(alloc, ctx->members);
	AtlFree(alloc, ctx->group_off);
	AtlFree(alloc, ctx->free_ids);
	AtlFree(alloc, ctx->bucket_lo);
	AtlFree(alloc, ctx->bucket_pos);
	AtlFree(alloc, ctx->bucket_next);
	AtlFree(alloc, ctx->bucket_size);
	memset(ctx, 0, sizeof(*ctx));
}

static void
AsmFreeBuild(const AtlAllocator *alloc, AtlAsmBuild *b)
{
	AtlFree(alloc, b->buf);
	AtlFree(alloc, b->next);
	AtlFree(alloc, b->piece_head);
	AtlFree(alloc, b->pages);
	AtlFree(alloc, b->gmem);
	AtlFree(alloc, b->peel_done);
	AtlFree(alloc, b->peel_loss);
	AtlFree(alloc, b->peel_mat);
	memset(b, 0, sizeof(*b));
}

/*
 * Extract the affinity groups from a packing result.  A member is free
 * when its row weight is 0; a page whose non-free members number less
 * than two has no internal affinity either, so those members are free
 * as well.  Free tuples are bucketed by size for largest-fit top-ups.
 */
static int
AsmPrepare(AtlAsmCtx *ctx, const AtlAllocator *alloc,
		   const AtlRowView *rv, const AtlAssembleOptions *opts,
		   char *errbuf, size_t errlen)
{
	uint32_t	n = opts->n_tuples;
	uint32_t   *scratch = NULL;	/* free list, then bucket fill cursor */
	uint32_t   *cnt = NULL;		/* per-size count, then size -> bucket */
	uint8_t	   *seen = NULL;
	uint32_t	n_members = 0;
	uint32_t	n_free = 0;
	uint32_t	n_sizes = 0;
	uint32_t	expected = 0;
	uint32_t	running = 0;
	int			rc = ATL_OK;

	ctx->rv = rv;
	ctx->sizes = opts->tuple_sizes;
	ctx->capacity = opts->page_capacity;
	ctx->n = n;
	ctx->target = opts->target_pages;

	for (uint32_t i = 0; i < n; i++)
	{
		if (opts->tuple_sizes[i] == 0 || opts->tuple_sizes[i] > opts->page_capacity)
			return AtlError(errbuf, errlen, ATL_ERR_INVALID,
							"atl_assemble: tuple %u size %zu does not fit page capacity %zu",
							i, opts->tuple_sizes[i], opts->page_capacity);
	}

	if (n == 0)
	{
		if (opts->target_pages != 0)
			return AtlError(errbuf, errlen, ATL_ERR_INVALID,
							"atl_assemble: %u target pages for an empty universe",
							opts->target_pages);
		return ATL_OK;
	}

	if (opts->target_pages == 0 || opts->n_pack_pages == 0 ||
		opts->pack_order == NULL || opts->pack_page_start == NULL)
		return AtlError(errbuf, errlen, ATL_ERR_INVALID,
						"atl_assemble: missing packing result or target page count");

	ctx->members = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	ctx->group_off = (uint32_t *) AtlAlloc(alloc,
										   ((size_t) opts->n_pack_pages + 1) * sizeof(uint32_t));
	scratch = (uint32_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint32_t));
	cnt = (uint32_t *) AtlAlloc(alloc, ((size_t) opts->page_capacity + 1) * sizeof(uint32_t));
	seen = (uint8_t *) AtlAlloc(alloc, (size_t) n * sizeof(uint8_t));
	if (ctx->members == NULL || ctx->group_off == NULL || scratch == NULL ||
		cnt == NULL || seen == NULL)
	{
		rc = ATL_ERR_NOMEM;
		goto cleanup;
	}
	memset(cnt, 0, ((size_t) opts->page_capacity + 1) * sizeof(uint32_t));
	memset(seen, 0, (size_t) n * sizeof(uint8_t));

	for (uint32_t p = 0; p < opts->n_pack_pages && rc == ATL_OK; p++)
	{
		uint32_t	start = opts->pack_page_start[p];
		uint32_t	end = (p + 1 < opts->n_pack_pages)
			? opts->pack_page_start[p + 1] : n;
		uint32_t	first = n_members;

		/* the packing pages must tile [0, n) exactly */
		if (start != expected || end < start || end > n)
		{
			rc = AtlError(errbuf, errlen, ATL_ERR_INVALID,
						  "atl_assemble: packing page %u spans [%u, %u) of %u, expected to start at %u",
						  p, start, end, n, expected);
			break;
		}
		expected = end;

		for (uint32_t pos = start; pos < end; pos++)
		{
			uint32_t	id = opts->pack_order[pos];

			if (id >= n || seen[id])
			{
				rc = AtlError(errbuf, errlen, ATL_ERR_INVALID,
							  "atl_assemble: packing order is not a permutation at position %u",
							  pos);
				break;
			}
			seen[id] = 1;
			ctx->total_bytes += opts->tuple_sizes[id];
			if (rv->weight(rv->ctx, id) > 0.0f)
				ctx->members[n_members++] = id;
			else
				scratch[n_free++] = id;
		}
		if (rc != ATL_OK)
			break;

		if (n_members - first < 2)
		{
			/* no affinity inside this page: everybody is free */
			while (n_members > first)
				scratch[n_free++] = ctx->members[--n_members];
		}
		else
			ctx->group_off[ctx->n_groups++] = first;
	}

	if (rc == ATL_OK && expected != n)
		rc = AtlError(errbuf, errlen, ATL_ERR_INVALID,
					  "atl_assemble: packing covers %u of %u tuples", expected, n);
	if (rc == ATL_OK && ctx->total_bytes > (size_t) opts->target_pages * opts->page_capacity)
		rc = AtlError(errbuf, errlen, ATL_ERR_INVALID,
					  "atl_assemble: %zu bytes do not fit %u pages of %zu bytes",
					  ctx->total_bytes, opts->target_pages, opts->page_capacity);
	if (rc != ATL_OK)
		goto cleanup;

	ctx->group_off[ctx->n_groups] = n_members;
	ctx->n_free = n_free;

	/* distinct free sizes, descending */
	for (uint32_t i = 0; i < n_free; i++)
		cnt[opts->tuple_sizes[scratch[i]]]++;
	for (size_t s = opts->page_capacity; s >= 1; s--)
	{
		if (cnt[s] > 0)
			n_sizes++;
	}
	ctx->n_sizes = n_sizes;

	if (n_sizes > 0)
	{
		uint32_t	v = 0;

		ctx->bucket_size = (size_t *) AtlAlloc(alloc, (size_t) n_sizes * sizeof(size_t));
		ctx->bucket_lo = (uint32_t *) AtlAlloc(alloc, ((size_t) n_sizes + 1) * sizeof(uint32_t));
		ctx->bucket_pos = (uint32_t *) AtlAlloc(alloc, (size_t) n_sizes * sizeof(uint32_t));
		ctx->bucket_next = (int32_t *) AtlAlloc(alloc, (size_t) n_sizes * sizeof(int32_t));
		if (n_free > 0)
			ctx->free_ids = (uint32_t *) AtlAlloc(alloc, (size_t) n_free * sizeof(uint32_t));
		if (ctx->bucket_size == NULL || ctx->bucket_lo == NULL ||
			ctx->bucket_pos == NULL || ctx->bucket_next == NULL ||
			(n_free > 0 && ctx->free_ids == NULL))
		{
			rc = ATL_ERR_NOMEM;
			goto cleanup;
		}

		/* bucket_lo doubles as the fill cursor in this pass */
		for (size_t s = opts->page_capacity; s >= 1; s--)
		{
			if (cnt[s] == 0)
				continue;
			ctx->bucket_size[v] = s;
			ctx->bucket_lo[v] = running;
			running += cnt[s];
			cnt[s] = v;				/* size -> bucket */
			v++;
		}
		ctx->bucket_lo[n_sizes] = running;
		memcpy(ctx->bucket_pos, ctx->bucket_lo, (size_t) n_sizes * sizeof(uint32_t));

		for (uint32_t i = 0; i < n_free; i++)
		{
			uint32_t	id = scratch[i];
			uint32_t	v2 = cnt[opts->tuple_sizes[id]];

			ctx->free_ids[ctx->bucket_pos[v2]++] = id;
		}
	}

cleanup:
	AtlFree(alloc, scratch);
	AtlFree(alloc, cnt);
	AtlFree(alloc, seen);
	if (rc != ATL_OK)
		AsmFreeCtx(alloc, ctx);
	return rc;
}

static void
AsmResetBuckets(AtlAsmCtx *ctx)
{
	for (uint32_t v = 0; v < ctx->n_sizes; v++)
	{
		ctx->bucket_pos[v] = ctx->bucket_lo[v];
		ctx->bucket_next[v] = (int32_t) v + 1;
	}
}

/*
 * Nearest non-exhausted bucket at or after v (-1 when there is none).
 * Sizes descend with the index, so this is the largest free tuple that
 * fits the room.  The skip pointer is path-compressed, so a run of
 * exhausted buckets is crossed once.
 */
static int32_t
AsmLiveBucket(AtlAsmCtx *ctx, int32_t v)
{
	int32_t		end = (int32_t) ctx->n_sizes;
	int32_t		root;
	int32_t		u;

	if (v < 0 || v >= end)
		return -1;

	root = v;
	while (root < end && ctx->bucket_pos[root] >= ctx->bucket_lo[root + 1])
		root = ctx->bucket_next[root];

	u = v;
	while (u != root)
	{
		int32_t	nxt = ctx->bucket_next[u];

		ctx->bucket_next[u] = root;
		u = nxt;
	}
	return root < end ? root : -1;
}

/* Take the largest free tuple that fits in room. */
static uint32_t
AsmTakeFree(AtlAsmCtx *ctx, size_t room)
{
	int32_t		lo = 0;
	int32_t		hi = (int32_t) ctx->n_sizes - 1;
	int32_t		v0 = -1;
	int32_t		v;
	uint32_t	id;

	if (ctx->n_sizes == 0)
		return ATL_ASM_NONE;

	/* sizes descend: the fitting buckets are a suffix of the list */
	while (lo <= hi)
	{
		int32_t	mid = lo + (hi - lo) / 2;

		if (ctx->bucket_size[mid] <= room)
		{
			v0 = mid;
			hi = mid - 1;
		}
		else
			lo = mid + 1;
	}

	v = AsmLiveBucket(ctx, v0);
	if (v < 0)
		return ATL_ASM_NONE;

	id = ctx->free_ids[ctx->bucket_pos[v]];
	ctx->bucket_pos[v]++;
	return id;
}

static int
AsmGrowBuf(AtlAsmBuild *b, uint32_t needed)
{
	const AtlAllocator *alloc = b->alloc;
	uint32_t	new_cap;
	uint32_t   *nbuf;
	uint32_t   *nnext;
	uint8_t	   *nhead;

	if (needed <= b->buf_cap)
		return ATL_OK;

	new_cap = b->buf_cap > 0 ? b->buf_cap : 1024;
	while (new_cap < needed)
	{
		if (new_cap > UINT32_MAX / 2)
			return ATL_ERR_NOMEM;
		new_cap *= 2;
	}

	nbuf = (uint32_t *) AtlAlloc(alloc, (size_t) new_cap * sizeof(uint32_t));
	nnext = (uint32_t *) AtlAlloc(alloc, (size_t) new_cap * sizeof(uint32_t));
	nhead = (uint8_t *) AtlAlloc(alloc, (size_t) new_cap * sizeof(uint8_t));
	if (nbuf == NULL || nnext == NULL || nhead == NULL)
	{
		AtlFree(alloc, nbuf);
		AtlFree(alloc, nnext);
		AtlFree(alloc, nhead);
		return ATL_ERR_NOMEM;
	}
	if (b->buf_cap > 0)
	{
		memcpy(nbuf, b->buf, (size_t) b->buf_cap * sizeof(uint32_t));
		memcpy(nnext, b->next, (size_t) b->buf_cap * sizeof(uint32_t));
		memcpy(nhead, b->piece_head, (size_t) b->buf_cap * sizeof(uint8_t));
	}
	AtlFree(alloc, b->buf);
	AtlFree(alloc, b->next);
	AtlFree(alloc, b->piece_head);
	b->buf = nbuf;
	b->next = nnext;
	b->piece_head = nhead;
	b->buf_cap = new_cap;
	return ATL_OK;
}

static int
AsmGrowPages(AtlAsmBuild *b, uint32_t needed)
{
	const AtlAllocator *alloc = b->alloc;
	uint32_t	new_cap;
	AtlAsmPage *npages;

	if (needed <= b->pages_cap)
		return ATL_OK;

	new_cap = b->pages_cap > 0 ? b->pages_cap : 1024;
	while (new_cap < needed)
	{
		if (new_cap > UINT32_MAX / 2)
			return ATL_ERR_NOMEM;
		new_cap *= 2;
	}

	npages = (AtlAsmPage *) AtlAlloc(alloc, (size_t) new_cap * sizeof(AtlAsmPage));
	if (npages == NULL)
		return ATL_ERR_NOMEM;
	if (b->pages_cap > 0)
		memcpy(npages, b->pages, (size_t) b->pages_cap * sizeof(AtlAsmPage));
	AtlFree(alloc, b->pages);
	b->pages = npages;
	b->pages_cap = new_cap;
	return ATL_OK;
}

/* gmem / peel_done / peel_loss hold k entries, peel_mat k * k */
static int
AsmGrowScratch(AtlAsmBuild *b, uint32_t k)
{
	const AtlAllocator *alloc = b->alloc;
	uint32_t	cap;
	uint32_t   *gmem;
	uint8_t	   *done;
	float	   *loss;
	float	   *mat;

	if (k <= b->gmem_cap)
		return ATL_OK;

	cap = b->gmem_cap > 0 ? b->gmem_cap : 64;
	while (cap < k)
	{
		if (cap > UINT32_MAX / 2 || (size_t) cap > SIZE_MAX / sizeof(float) / (size_t) cap / 2)
			return ATL_ERR_NOMEM;
		cap *= 2;
	}

	gmem = (uint32_t *) AtlAlloc(alloc, (size_t) cap * sizeof(uint32_t));
	done = (uint8_t *) AtlAlloc(alloc, (size_t) cap * sizeof(uint8_t));
	loss = (float *) AtlAlloc(alloc, (size_t) cap * sizeof(float));
	mat = (float *) AtlAlloc(alloc, (size_t) cap * (size_t) cap * sizeof(float));
	if (gmem == NULL || done == NULL || loss == NULL || mat == NULL)
	{
		AtlFree(alloc, gmem);
		AtlFree(alloc, done);
		AtlFree(alloc, loss);
		AtlFree(alloc, mat);
		return ATL_ERR_NOMEM;
	}
	AtlFree(alloc, b->gmem);
	AtlFree(alloc, b->peel_done);
	AtlFree(alloc, b->peel_loss);
	AtlFree(alloc, b->peel_mat);
	b->gmem = gmem;
	b->peel_done = done;
	b->peel_loss = loss;
	b->peel_mat = mat;
	b->gmem_cap = cap;
	return ATL_OK;
}

/* Put one tuple on the page under construction. */
static int
AsmPlace(AtlAsmBuild *b, uint32_t id, int head)
{
	if (b->emit)
	{
		int			rc = AsmGrowBuf(b, b->buf_len + 1);

		if (rc != ATL_OK)
			return rc;
		b->buf[b->buf_len] = id;
		b->piece_head[b->buf_len] = head ? ATL_ASM_HEAD : ATL_ASM_MID;
		b->next[b->buf_len] = ATL_ASM_NONE;
		if (b->cur_tail == ATL_ASM_NONE)
			b->cur_head = b->buf_len;
		else
			b->next[b->cur_tail] = b->buf_len;
		b->cur_tail = b->buf_len;
		b->buf_len++;
	}
	b->cur_len++;
	b->cur_used += b->ctx->sizes[id];
	if (head)
		b->cur_pieces++;
	return ATL_OK;
}

static int
AsmClose(AtlAsmBuild *b)
{
	int			rc;

	if (b->cur_len == 0)
		return ATL_OK;

	if (b->emit)
	{
		AtlAsmPage *pg;

		rc = AsmGrowPages(b, b->n_pages + 1);
		if (rc != ATL_OK)
			return rc;
		pg = &b->pages[b->n_pages];
		pg->head = b->cur_head;
		pg->tail = b->cur_tail;
		pg->n_live = b->cur_len;
		pg->n_pieces = b->cur_pieces;
		pg->used = b->cur_used;
	}
	b->n_pages++;
	b->cur_len = 0;
	b->cur_pieces = 0;
	b->cur_used = 0;
	b->cur_head = ATL_ASM_NONE;
	b->cur_tail = ATL_ASM_NONE;
	return ATL_OK;
}

/*
 * Top up the page under construction with the least connected members
 * of the unplaced group range gmem[p0 .. *k), until it reaches the
 * budget or no member fits.  The peeled members are placed as one
 * piece; the remainder keeps its relative order in gmem[p0 .. *k).
 */
static int
AsmPeel(AtlAsmBuild *b, size_t budget, uint32_t p0, uint32_t *k)
{
	AtlAsmCtx  *ctx = b->ctx;
	const AtlRowView *rv = ctx->rv;
	uint32_t	m = *k - p0;
	uint32_t	w;
	int			rc;

	rc = AsmGrowScratch(b, m);
	if (rc != ATL_OK)
		return rc;

	for (uint32_t i = 0; i < m; i++)
	{
		volatile float rest = 0.0f;

		b->peel_done[i] = 0;
		rv->begin(rv->ctx, b->gmem[p0 + i]);
		for (uint32_t j = 0; j < m; j++)
		{
			float		a = 0.0f;

			if (j != i)
				a = rv->lookup(rv->ctx, b->gmem[p0 + j]);
			b->peel_mat[(size_t) i * m + j] = a;
			rest = rest + a;
		}
		b->peel_loss[i] = rest;
	}

	while (b->cur_used < budget)
	{
		int			best = -1;
		float		best_loss = 0.0f;

		for (uint32_t i = 0; i < m; i++)
		{
			if (b->peel_done[i])
				continue;
			if (b->cur_used + ctx->sizes[b->gmem[p0 + i]] > ctx->capacity)
				continue;
			if (best < 0 || b->peel_loss[i] < best_loss)
			{
				best = (int) i;
				best_loss = b->peel_loss[i];
			}
		}
		if (best < 0)
			break;

		rc = AsmPlace(b, b->gmem[p0 + best], b->peel_placed == 0);
		if (rc != ATL_OK)
			return rc;
		b->peel_placed++;
		b->peel_done[best] = 1;
		for (uint32_t j = 0; j < m; j++)
		{
			if (!b->peel_done[j])
				b->peel_loss[j] -= b->peel_mat[(size_t) j * m + best];
		}
	}

	/* keep the remainder, in order, at gmem[p0 ..) */
	w = p0;
	for (uint32_t i = 0; i < m; i++)
	{
		if (!b->peel_done[i])
			b->gmem[w++] = b->gmem[p0 + i];
	}
	*k = w;
	return ATL_OK;
}

/*
 * One whole-group plan for a per-page budget.  Returns the page count
 * in b->n_pages; with b->emit the per-page tuple lists are kept too.
 */
static int
AsmBuild(AtlAsmBuild *b, size_t budget, int allow_split)
{
	AtlAsmCtx  *ctx = b->ctx;
	int			rc = ATL_OK;

	b->buf_len = 0;
	b->n_pages = 0;
	b->cur_len = 0;
	b->cur_pieces = 0;
	b->cur_head = ATL_ASM_NONE;
	b->cur_tail = ATL_ASM_NONE;
	b->cur_used = 0;
	b->n_underfilled = 0;
	b->n_splits = 0;
	AsmResetBuckets(ctx);

	for (uint32_t g = 0; g < ctx->n_groups && rc == ATL_OK; g++)
	{
		uint32_t	k = ctx->group_off[g + 1] - ctx->group_off[g];
		uint32_t	p0 = 0;			/* start of the unplaced remainder */

		rc = AsmGrowScratch(b, k);
		if (rc != ATL_OK)
			break;
		memcpy(b->gmem, ctx->members + ctx->group_off[g], (size_t) k * sizeof(uint32_t));

		while (p0 < k)
		{
			size_t		gbytes = 0;

			for (uint32_t i = p0; i < k; i++)
				gbytes += ctx->sizes[b->gmem[i]];

			if (b->cur_used == 0 || b->cur_used + gbytes <= budget)
			{
				/* whole (rest of the) group: one piece */
				for (uint32_t i = p0; i < k && rc == ATL_OK; i++)
					rc = AsmPlace(b, b->gmem[i], i == p0);
				p0 = k;
				if (rc == ATL_OK && b->cur_used >= budget)
					rc = AsmClose(b);
				continue;
			}
			if (b->cur_used + gbytes <= ctx->capacity)
			{
				/* overshoots the budget but fits: take it, close here */
				for (uint32_t i = p0; i < k && rc == ATL_OK; i++)
					rc = AsmPlace(b, b->gmem[i], i == p0);
				p0 = k;
				if (rc == ATL_OK)
					rc = AsmClose(b);
				continue;
			}

			/* does not fit: finish the page, then start a new one */
			while (rc == ATL_OK && b->cur_used < budget)
			{
				uint32_t	id = AsmTakeFree(ctx, budget - b->cur_used);

				if (id == ATL_ASM_NONE)
					break;
				rc = AsmPlace(b, id, 1);
			}
			if (rc != ATL_OK)
				break;

			if (b->cur_used < budget)
			{
				if (!allow_split)
					b->n_underfilled++;
				else
				{
					uint32_t	before = k;

					b->peel_placed = 0;
					rc = AsmPeel(b, budget, p0, &k);
					if (rc == ATL_OK && k < before)
						b->n_splits++;
					if (rc == ATL_OK && b->cur_used < budget)
						b->n_underfilled++;
				}
			}
			if (rc != ATL_OK)
				break;

			if (p0 < k || b->cur_used >= budget)
				rc = AsmClose(b);
		}
	}

	/* the remaining free tuples, largest size first, budget per page */
	while (rc == ATL_OK)
	{
		uint32_t	id = ATL_ASM_NONE;

		if (b->cur_len > 0 && b->cur_used < budget)
			id = AsmTakeFree(ctx, budget - b->cur_used);
		else if (b->cur_len == 0)
			id = AsmTakeFree(ctx, ctx->capacity);
		if (id == ATL_ASM_NONE)
		{
			if (b->cur_len == 0)
				break;
			rc = AsmClose(b);
			continue;
		}
		rc = AsmPlace(b, id, 1);
	}
	if (rc == ATL_OK && (b->cur_len > 0 || b->n_pages == 0))
		rc = AsmClose(b);

	return rc;
}

static void
AsmCount(AtlAsmBuild *b, uint32_t pos, uint32_t *n_live, uint32_t *n_pieces,
		 size_t *used)
{
	*n_live = 0;
	*n_pieces = 0;
	*used = 0;
	for (; pos != ATL_ASM_NONE; pos = b->next[pos])
	{
		(*n_live)++;
		if (b->piece_head[pos] == ATL_ASM_HEAD)
			(*n_pieces)++;
		*used += b->ctx->sizes[b->buf[pos]];
	}
}

/* Append buffer position c to page p. */
static void
AsmLink(AtlAsmBuild *b, uint32_t p, uint32_t c, int head)
{
	AtlAsmPage *pg = &b->pages[p];

	if (pg->tail == ATL_ASM_NONE)
		pg->head = c;
	else
		b->next[pg->tail] = c;
	pg->tail = c;
	b->next[c] = ATL_ASM_NONE;
	b->piece_head[c] = head ? ATL_ASM_HEAD : ATL_ASM_MID;
	pg->n_live++;
	pg->used += b->ctx->sizes[b->buf[c]];
	if (head)
		pg->n_pieces++;
}

/* Remove buffer position c from page p. */
static void
AsmUnlink(AtlAsmBuild *b, uint32_t p, uint32_t c)
{
	AtlAsmPage *pg = &b->pages[p];

	if (c == pg->head)
	{
		pg->head = b->next[c];
		if (pg->tail == c)
			pg->tail = ATL_ASM_NONE;
	}
	else
	{
		uint32_t	u = pg->head;

		while (b->next[u] != c)
			u = b->next[u];
		b->next[u] = b->next[c];
		if (pg->tail == c)
			pg->tail = u;
	}

	if (b->piece_head[c] == ATL_ASM_HEAD)
	{
		/* the rest of the piece continues without its first tuple */
		uint32_t	q = b->next[c];

		if (q != ATL_ASM_NONE && b->piece_head[q] == ATL_ASM_MID)
			b->piece_head[q] = ATL_ASM_HEAD;
		else
			pg->n_pieces--;
	}
	b->next[c] = ATL_ASM_NONE;
	pg->n_live--;
	pg->used -= b->ctx->sizes[b->buf[c]];
}

static int
AsmNewPage(AtlAsmBuild *b, uint32_t *p)
{
	int			rc = AsmGrowPages(b, b->n_pages + 1);
	AtlAsmPage *pg;

	if (rc != ATL_OK)
		return rc;
	pg = &b->pages[b->n_pages];
	pg->head = ATL_ASM_NONE;
	pg->tail = ATL_ASM_NONE;
	pg->n_live = 0;
	pg->n_pieces = 0;
	pg->used = 0;
	*p = b->n_pages;
	b->n_pages++;
	return ATL_OK;
}

/*
 * Piece boundary of page p closest to half of its bytes, or
 * ATL_ASM_NONE when the page is a single piece.
 */
static uint32_t
AsmMiddleBoundary(AtlAsmBuild *b, const AtlAsmPage *pg)
{
	size_t		half = pg->used / 2;
	size_t		acc = 0;
	size_t		best_dist = 0;
	uint32_t	best = ATL_ASM_NONE;

	if (pg->n_pieces < 2)
		return ATL_ASM_NONE;

	for (uint32_t pos = pg->head; pos != ATL_ASM_NONE; pos = b->next[pos])
	{
		if (pos != pg->head && b->piece_head[pos] == ATL_ASM_HEAD)
		{
			size_t	dist = acc > half ? acc - half : half - acc;

			if (best == ATL_ASM_NONE || dist < best_dist)
			{
				best = pos;
				best_dist = dist;
			}
		}
		acc += b->ctx->sizes[b->buf[pos]];
	}
	return best;
}

/* Lossless: move everything from position c on to a new page. */
static int
AsmSplitPage(AtlAsmBuild *b, uint32_t p, uint32_t c)
{
	AtlAsmPage *pg = &b->pages[p];
	uint32_t	old_tail = pg->tail;
	uint32_t	u = pg->head;
	uint32_t	n_live;
	uint32_t	n_pieces;
	size_t		used;
	uint32_t	np;
	int			rc;

	while (b->next[u] != c)
		u = b->next[u];
	b->next[u] = ATL_ASM_NONE;
	AsmCount(b, c, &n_live, &n_pieces, &used);

	rc = AsmNewPage(b, &np);
	if (rc != ATL_OK)
	{
		b->next[u] = c;
		return rc;
	}
	pg = &b->pages[p];
	pg->tail = u;
	pg->n_live -= n_live;
	pg->n_pieces -= n_pieces;
	pg->used -= used;
	pg = &b->pages[np];
	pg->head = c;
	pg->tail = old_tail;
	pg->n_live = n_live;
	pg->n_pieces = n_pieces;
	pg->used = used;
	return ATL_OK;
}

/*
 * Member of page p with the smallest affinity to the rest of the page
 * (its loss if moved out), or ATL_ASM_NONE for a singleton page.
 */
static uint32_t
AsmWeakest(AtlAsmBuild *b, const AtlAsmPage *pg, float *loss_out)
{
	uint32_t	n = 0;
	uint32_t	best = ATL_ASM_NONE;
	float		best_loss = 0.0f;
	int			rc;

	if (pg->n_live < 2)
		return ATL_ASM_NONE;

	rc = AsmGrowScratch(b, pg->n_live);
	if (rc != ATL_OK)
		return ATL_ASM_NONE;	/* reported by the caller's next allocation */

	for (uint32_t pos = pg->head; pos != ATL_ASM_NONE; pos = b->next[pos])
		b->gmem[n++] = pos;

	for (uint32_t i = 0; i < n; i++)
	{
		volatile float loss = 0.0f;

		b->ctx->rv->begin(b->ctx->rv->ctx, b->buf[b->gmem[i]]);
		for (uint32_t j = 0; j < n; j++)
		{
			if (j != i)
				loss = loss + b->ctx->rv->lookup(b->ctx->rv->ctx, b->buf[b->gmem[j]]);
		}
		if (best == ATL_ASM_NONE || loss < best_loss)
		{
			best = b->gmem[i];
			best_loss = loss;
		}
	}
	*loss_out = best_loss;
	return best;
}

/* Lossy: give buffer position c (of page p) a page of its own. */
static int
AsmEvict(AtlAsmBuild *b, uint32_t p, uint32_t c)
{
	uint32_t	np;
	int			rc;

	AsmUnlink(b, p, c);
	rc = AsmNewPage(b, &np);
	if (rc != ATL_OK)
		return rc;
	AsmLink(b, np, c, 1);
	return ATL_OK;
}

/* Bring a plan with fewer than target pages up to the target. */
static int
AsmInflate(AtlAsmBuild *b)
{
	AtlAsmCtx  *ctx = b->ctx;

	while (b->n_pages < ctx->target)
	{
		int			best = -1;
		uint32_t	best_pos = ATL_ASM_NONE;
		size_t		best_used = 0;
		float		best_loss = 0.0f;
		int			rc;

		/* 1. lossless: halve the fullest page that holds several pieces */
		for (uint32_t p = 0; p < b->n_pages; p++)
		{
			uint32_t	c;

			if (b->pages[p].n_pieces < 2)
				continue;
			c = AsmMiddleBoundary(b, &b->pages[p]);
			if (c == ATL_ASM_NONE)
				continue;
			if (best < 0 || b->pages[p].used > best_used)
			{
				best = (int) p;
				best_pos = c;
				best_used = b->pages[p].used;
			}
		}
		if (best >= 0)
		{
			rc = AsmSplitPage(b, (uint32_t) best, best_pos);
			if (rc != ATL_OK)
				return rc;
			b->n_resplits++;
			continue;
		}

		/* 2. lossy: move the weakest member of the fullest such page out */
		best = -1;
		for (uint32_t p = 0; p < b->n_pages; p++)
		{
			float		loss = 0.0f;
			uint32_t	c = AsmWeakest(b, &b->pages[p], &loss);

			if (c == ATL_ASM_NONE)
				continue;
			if (best < 0 || loss < best_loss ||
				(loss == best_loss && b->pages[p].used > b->pages[best].used))
			{
				best = (int) p;
				best_pos = c;
				best_loss = loss;
			}
		}
		if (best < 0)
			return ATL_ERR_INTERNAL;
		rc = AsmEvict(b, (uint32_t) best, best_pos);
		if (rc != ATL_OK)
			return rc;
		b->n_evictions++;
	}
	return ATL_OK;
}

/*
 * Bring a plan with more than target pages down to the target: the
 * tuples of the last page move into the slack of earlier pages.
 */
static int
AsmDeflate(AtlAsmBuild *b)
{
	AtlAsmCtx  *ctx = b->ctx;

	while (b->n_pages > ctx->target)
	{
		uint32_t	last = b->n_pages - 1;
		uint32_t	pos = b->pages[last].head;

		while (pos != ATL_ASM_NONE)
		{
			uint32_t	nxt = b->next[pos];
			size_t		s = ctx->sizes[b->buf[pos]];
			uint32_t	q;

			for (q = 0; q < last; q++)
			{
				if (b->pages[q].used + s <= ctx->capacity)
					break;
			}
			if (q == last)
				return ATL_ERR_INTERNAL;
			AsmUnlink(b, last, pos);
			AsmLink(b, q, pos, 1);
			pos = nxt;
		}
		b->n_pages--;
	}
	return ATL_OK;
}

static int
AsmEmit(AtlAsmBuild *b, AtlAssembleResult *out)
{
	AtlAsmCtx  *ctx = b->ctx;
	const AtlAllocator *alloc = b->alloc;
	uint8_t	   *seen;
	uint32_t	k = 0;
	int			rc = ATL_OK;

	if (b->n_pages != ctx->target)
		return ATL_ERR_INTERNAL;

	out->order = (uint32_t *) AtlAlloc(alloc, (size_t) ctx->n * sizeof(uint32_t));
	out->page_assignment = (int32_t *) AtlAlloc(alloc, (size_t) ctx->n * sizeof(int32_t));
	out->page_start = (uint32_t *) AtlAlloc(alloc, (size_t) ctx->target * sizeof(uint32_t));
	out->page_used = (size_t *) AtlAlloc(alloc, (size_t) ctx->target * sizeof(size_t));
	seen = (uint8_t *) AtlAlloc(alloc, (size_t) ctx->n * sizeof(uint8_t));
	if (out->order == NULL || out->page_assignment == NULL ||
		out->page_start == NULL || out->page_used == NULL || seen == NULL)
	{
		AtlFree(alloc, seen);
		return ATL_ERR_NOMEM;
	}
	memset(seen, 0, (size_t) ctx->n * sizeof(uint8_t));

	for (uint32_t p = 0; p < b->n_pages && rc == ATL_OK; p++)
	{
		const AtlAsmPage *pg = &b->pages[p];
		size_t		used = 0;

		out->page_start[p] = k;
		if (pg->n_live == 0)
			rc = ATL_ERR_INTERNAL;
		for (uint32_t pos = pg->head; pos != ATL_ASM_NONE && rc == ATL_OK; pos = b->next[pos])
		{
			uint32_t	id = b->buf[pos];

			if (id >= ctx->n || seen[id])
			{
				rc = ATL_ERR_INTERNAL;
				break;
			}
			seen[id] = 1;
			out->order[k++] = id;
			out->page_assignment[id] = (int32_t) p;
			used += ctx->sizes[id];
		}
		if (used > ctx->capacity || used != pg->used)
			rc = ATL_ERR_INTERNAL;
		out->page_used[p] = used;
	}
	AtlFree(alloc, seen);

	if (rc == ATL_OK && k != ctx->n)
		rc = ATL_ERR_INTERNAL;
	if (rc != ATL_OK)
	{
		atl_assemble_result_free(alloc, out);
		return rc;
	}

	out->n_pages = b->n_pages;
	out->n_tuples = ctx->n;
	return ATL_OK;
}

int
atl_assemble(const AtlAllocator *alloc, const AtlRowView *rv,
			 const AtlAssembleOptions *opts, AtlAssembleResult *out,
			 char *errbuf, size_t errlen)
{
 AtlAsmCtx	ctx;
	AtlAsmBuild b;
	size_t		budget;
	int			allow_split = 0;
	int			rc;

	if (out != NULL)
		memset(out, 0, sizeof(*out));

	if (opts == NULL || rv == NULL || out == NULL ||
		opts->tuple_sizes == NULL || opts->page_capacity == 0 ||
		rv->weight == NULL || rv->begin == NULL || rv->lookup == NULL)
		return AtlError(errbuf, errlen, ATL_ERR_INVALID,
						"atl_assemble: missing options or row view");

	memset(&ctx, 0, sizeof(ctx));
	memset(&b, 0, sizeof(b));
	b.ctx = &ctx;
	b.alloc = alloc;

	rc = AsmPrepare(&ctx, alloc, rv, opts, errbuf, errlen);
	if (rc != ATL_OK)
		return rc;

	if (ctx.n == 0)
	{
		AsmFreeCtx(alloc, &ctx);
		return ATL_OK;
	}

	/*
	 * Smallest budget whose whole-group plan needs at most target pages.
	 * When even a full-capacity budget needs more, the free tuples
	 * cannot fill the pages and the plan is built with peeling.
	 */
	budget = (ctx.total_bytes + ctx.target - 1) / ctx.target;
	rc = AsmBuild(&b, ctx.capacity, 0);
	if (rc != ATL_OK)
		goto cleanup;

	if (b.n_pages <= ctx.target)
	{
		size_t	lo = budget;
		size_t	hi = ctx.capacity;

		rc = AsmBuild(&b, lo, 0);
		while (rc == ATL_OK && b.n_pages > ctx.target && lo + 1 < hi)
		{
			size_t	mid = lo + (hi - lo) / 2;

			rc = AsmBuild(&b, mid, 0);
			if (rc != ATL_OK)
				break;
			if (b.n_pages > ctx.target)
				lo = mid;
			else
				hi = mid;
		}
		if (rc == ATL_OK && b.n_pages > ctx.target)
			budget = hi;
	}
	else
		allow_split = 1;

	b.emit = 1;
	rc = AsmBuild(&b, budget, allow_split);
	if (rc != ATL_OK)
		goto cleanup;

	if (b.n_pages < ctx.target)
		rc = AsmInflate(&b);
	else if (b.n_pages > ctx.target)
		rc = AsmDeflate(&b);
	if (rc != ATL_OK)
	{
		rc = AtlError(errbuf, errlen, rc,
					  "atl_assemble: cannot fit %u tuples into %u pages (%u groups, %u free, %u peeled, %u underfilled)",
					  ctx.n, ctx.target, ctx.n_groups, ctx.n_free, b.n_splits, b.n_underfilled);
		goto cleanup;
	}

	rc = AsmEmit(&b, out);
	if (rc != ATL_OK)
	{
		rc = AtlError(errbuf, errlen, rc,
					  "atl_assemble: internal error while emitting the page plan");
		goto cleanup;
	}

	out->n_groups = ctx.n_groups;
	out->n_free = ctx.n_free;
	out->n_splits = b.n_splits;
	out->n_resplits = b.n_resplits;
	out->n_evictions = b.n_evictions;
	out->n_underfilled = b.n_underfilled;
	out->budget = budget;

cleanup:
	AsmFreeBuild(alloc, &b);
	AsmFreeCtx(alloc, &ctx);
	if (rc != ATL_OK)
	{
		atl_assemble_result_free(alloc, out);
		memset(out, 0, sizeof(*out));
	}
	return rc;
}

void
atl_assemble_result_free(const AtlAllocator *alloc, AtlAssembleResult *res)
{
	if (res == NULL)
		return;

	AtlFree(alloc, res->order);
	AtlFree(alloc, res->page_assignment);
	AtlFree(alloc, res->page_start);
	AtlFree(alloc, res->page_used);
	memset(res, 0, sizeof(*res));
}
