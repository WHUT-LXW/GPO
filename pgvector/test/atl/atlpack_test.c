/*
 * atlpack_test.c -- standalone unit tests for the ATL packing core
 *
 * Builds without PostgreSQL:
 *   make -C pgvector/test/atl
 *   pgvector/test/atl/atlpack_test
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "atlpack.h"

#define TEST_PAGE_CAPACITY (8192 - 24 - 8)	/* BLCKSZ - header - opaque */
#define TEST_PAGE_HEADER 24
#define TEST_PAGE_OPAQUE 8
#define TEST_ITEMID 4
#define MAX_EDGES 16

#define TEST_MAXALIGN(len) (((len) + 7) & ~((size_t) 7))
/* Real HNSW tuple sizes are MAXALIGN(payload) + ItemIdData. */
#define TEST_TUPLE_SIZE(payload) (TEST_MAXALIGN(payload) + TEST_ITEMID)

typedef struct TestEdge
{
	uint32_t	partner;
	float		weight;
}			TestEdge;

typedef struct TestView
{
	uint32_t	n;
	TestEdge   *edges;			/* n * MAX_EDGES */
	int		   *n_edges;
	float	   *weights;
	uint32_t	current;
	uint64_t	rng;
}			TestView;

static int		failures = 0;

#define CHECK(cond, ...) \
	do { \
		if (!(cond)) \
		{ \
			fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
			fprintf(stderr, __VA_ARGS__); \
			fprintf(stderr, "\n"); \
			failures++; \
		} \
	} while (0)

static void
TestViewInit(TestView *v, uint32_t n, uint64_t seed)
{
	v->n = n;
	v->edges = (TestEdge *) calloc((size_t) n * MAX_EDGES, sizeof(TestEdge));
	v->n_edges = (int *) calloc(n, sizeof(int));
	v->weights = (float *) calloc(n, sizeof(float));
	v->current = 0;
	v->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
	if (v->edges == NULL || v->n_edges == NULL || v->weights == NULL)
	{
		fprintf(stderr, "out of memory\n");
		exit(2);
	}
}

static void
TestViewFree(TestView *v)
{
	free(v->edges);
	free(v->n_edges);
	free(v->weights);
	memset(v, 0, sizeof(*v));
}

static void
TestAddEdge(TestView *v, uint32_t a, uint32_t b, float weight)
{
	if (a >= v->n || b >= v->n || a == b)
		return;
	if (v->n_edges[a] >= MAX_EDGES || v->n_edges[b] >= MAX_EDGES)
	{
		fprintf(stderr, "too many test edges\n");
		exit(2);
	}
	v->edges[(size_t) a * MAX_EDGES + v->n_edges[a]].partner = b;
	v->edges[(size_t) a * MAX_EDGES + v->n_edges[a]].weight = weight;
	v->n_edges[a]++;

	v->edges[(size_t) b * MAX_EDGES + v->n_edges[b]].partner = a;
	v->edges[(size_t) b * MAX_EDGES + v->n_edges[b]].weight = weight;
	v->n_edges[b]++;

	v->weights[a] += weight;
	v->weights[b] += weight;
}

static float
TestWeight(void *ctx, uint32_t id)
{
	TestView   *v = (TestView *) ctx;

	return id < v->n ? v->weights[id] : 0.0f;
}

static void
TestBegin(void *ctx, uint32_t id)
{
	((TestView *) ctx)->current = id;
}

static float
TestLookup(void *ctx, uint32_t partner)
{
	TestView   *v = (TestView *) ctx;
	uint32_t	t = v->current;

	if (t >= v->n)
		return 0.0f;
	for (int i = 0; i < v->n_edges[t]; i++)
	{
		TestEdge   *e = &v->edges[(size_t) t * MAX_EDGES + i];

		if (e->partner == partner)
			return e->weight;
	}
	return 0.0f;
}

static int
TestTopK(void *ctx, uint32_t id, uint32_t *out, int max)
{
	TestView   *v = (TestView *) ctx;
	int			n = 0;

	if (id >= v->n)
		return 0;
	for (int i = 0; i < v->n_edges[id] && n < max; i++)
		out[n++] = v->edges[(size_t) id * MAX_EDGES + i].partner;
	return n;
}

static double
TestRandom(void *ctx)
{
	TestView   *v = (TestView *) ctx;

	/* xorshift64* */
	v->rng ^= v->rng >> 12;
	v->rng ^= v->rng << 25;
	v->rng ^= v->rng >> 27;
	return (double) ((v->rng * 2685821657736338717ULL) >> 11) /
		(double) (1ULL << 53);
}

static AtlRowView
TestRowView(TestView *v)
{
	AtlRowView	rv;

	rv.weight = TestWeight;
	rv.begin = TestBegin;
	rv.lookup = TestLookup;
	rv.topk = TestTopK;
	rv.random = TestRandom;
	rv.ctx = v;
	return rv;
}

/* ----------------------------------------------------------------
 * Page planning
 * ---------------------------------------------------------------- */

static void
TestPlanPagesBasic(void)
{
	size_t		sizes[] = {100, 200, 300, 8000, 50};
	uint32_t	order[] = {0, 1, 2, 3, 4};
	uint32_t	start[8];
	uint32_t	count[8];
	size_t		used[8];
	int			n_pages;

	n_pages = atl_plan_pages(sizes, order, 5, TEST_PAGE_CAPACITY,
							 start, count, used, 8);
	CHECK(n_pages == 2, "expected 2 pages, got %d", n_pages);
	if (n_pages == 2)
	{
		CHECK(start[0] == 0 && start[1] == 3, "bad starts %u %u",
			  start[0], start[1]);
		CHECK(count[0] == 3 && count[1] == 2, "bad counts %u %u",
			  count[0], count[1]);
		CHECK(used[0] == 600 && used[1] == 8050, "bad used %zu %zu",
			  used[0], used[1]);
	}

	/* Sizing pass with all outputs NULL */
	CHECK(atl_plan_pages(sizes, order, 5, TEST_PAGE_CAPACITY,
						 NULL, NULL, NULL, 0) == 2,
		  "sizing pass disagreed");
}

static void
TestPlanPagesInvalid(void)
{
	size_t		bad_zero[] = {0};
	size_t		bad_big[] = {TEST_PAGE_CAPACITY + 4};
	uint32_t	order[] = {0};

	CHECK(atl_plan_pages(bad_zero, order, 1, TEST_PAGE_CAPACITY,
						 NULL, NULL, NULL, 0) == -1,
		  "zero-sized tuple accepted");
	CHECK(atl_plan_pages(bad_big, order, 1, TEST_PAGE_CAPACITY,
						 NULL, NULL, NULL, 0) == -1,
		  "oversized tuple accepted");
	CHECK(atl_plan_pages(bad_big, NULL, 1, TEST_PAGE_CAPACITY,
						 NULL, NULL, NULL, 0) == -1,
		  "NULL order accepted");
	CHECK(atl_plan_pages(bad_big, order, 1, 0,
						 NULL, NULL, NULL, 0) == -1,
		  "zero capacity accepted");
}

/* ----------------------------------------------------------------
 * Packing invariants
 * ---------------------------------------------------------------- */

/*
 * Simulate PostgreSQL PageAddItem's own arithmetic: pd_lower grows by
 * one ItemIdData, pd_upper by MAXALIGN(tuple length), and insertion
 * fails if lower > upper.  This is independent of the module's
 * capacity formula, so it catches off-by-one errors in the byte plan.
 */
static void
CheckPageFillSimulation(const AtlPackOptions *opts, const AtlPackResult *res)
{
	for (uint32_t p = 0; p < res->n_pages; p++)
	{
		uint32_t	start = res->page_start[p];
		uint32_t	end = (p + 1 < res->n_pages)
			? res->page_start[p + 1] : opts->n_tuples;
		size_t		lower = TEST_PAGE_HEADER;
		size_t		upper = 8192 - TEST_PAGE_OPAQUE;

		for (uint32_t i = start; i < end; i++)
		{
			uint32_t	id = res->order[i];
			size_t		payload = opts->tuple_sizes[id] - TEST_ITEMID;

			lower += TEST_ITEMID;
			upper -= TEST_MAXALIGN(payload);
			CHECK(lower <= upper,
				  "PageAddItem simulation failed on page %u: lower=%zu upper=%zu",
				  p, lower, upper);
		}
	}
}

static void
CheckPackResult(const AtlPackOptions *opts, const AtlPackResult *res)
{
	uint8_t    *seen;
	size_t		total = 0;

	CHECK(res->n_tuples == opts->n_tuples, "n_tuples mismatch");
	seen = (uint8_t *) calloc(opts->n_tuples, 1);
	if (seen == NULL)
	{
		fprintf(stderr, "out of memory\n");
		exit(2);
	}
	for (uint32_t i = 0; i < opts->n_tuples; i++)
	{
		uint32_t	id = res->order[i];

		CHECK(id < opts->n_tuples, "order[%u]=%u out of range", i, id);
		if (id < opts->n_tuples)
		{
			CHECK(!seen[id], "tuple %u appears twice", id);
			seen[id] = 1;
		}
		total += opts->tuple_sizes[id];
	}
	free(seen);

	CHECK(total <= (size_t) res->n_pages * opts->page_capacity,
		  "packed bytes exceed page count capacity");

	for (uint32_t p = 0; p < res->n_pages; p++)
	{
		size_t		used = 0;
		uint32_t	start = res->page_start[p];
		uint32_t	end = (p + 1 < res->n_pages) ? res->page_start[p + 1] : opts->n_tuples;

		CHECK(start < end, "empty page %u", p);
		for (uint32_t i = start; i < end; i++)
			used += opts->tuple_sizes[res->order[i]];
		CHECK(used == res->page_used[p], "page %u used %zu recorded %zu",
			  p, used, res->page_used[p]);
		CHECK(used <= opts->page_capacity, "page %u over capacity: %zu > %zu",
			  p, used, opts->page_capacity);
	}

	CheckPageFillSimulation(opts, res);
}

static void
TestPackRandomPermutation(void)
{
	uint32_t	n = 20000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	uint32_t	order_check[8];
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult res;
	char		err[256];
	int			rc;

	for (uint32_t i = 0; i < n; i++)
	{
		/* Sizes are 4-byte aligned like MAXALIGN'ed tuples, and some
		 * tuples are near a full page. */
		uint32_t	s = 40 + (uint32_t) (rand() % 1200);

		if (i % 997 == 0)
			s = 7700 + (uint32_t) (rand() % 300);
		sizes[i] = TEST_TUPLE_SIZE(s);
		if (sizes[i] > TEST_PAGE_CAPACITY)
			sizes[i] = TEST_PAGE_CAPACITY;
	}

	TestViewInit(&v, n, 12345);
	for (uint32_t i = 0; i < n; i++)
	{
		TestAddEdge(&v, i, (i * 7 + 3) % n, 1.0f + (float) (i % 5));
		TestAddEdge(&v, i, (i * 13 + 11) % n, 1.0f);
	}
	rv = TestRowView(&v);

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = n;
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	opts.seed_softmax = 10;
	opts.refine_iterations = 3;
	opts.top_affinity = 8;

	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc == ATL_OK)
	{
		CheckPackResult(&opts, &res);

		/* Replaying the page fill must also respect capacity and
		 * cover the whole order. */
		{
			uint32_t   *start = (uint32_t *) malloc((size_t) n * sizeof(uint32_t));
			uint32_t   *count = (uint32_t *) malloc((size_t) n * sizeof(uint32_t));
			size_t	   *used = (size_t *) malloc((size_t) n * sizeof(size_t));
			int			replay;

			replay = atl_plan_pages(sizes, res.order, n, TEST_PAGE_CAPACITY,
									start, count, used, (int) n);
			CHECK(replay > 0, "plan replay failed");
			if (replay > 0)
			{
				uint32_t	sum = 0;

				for (int p = 0; p < replay; p++)
				{
					CHECK(used[p] <= TEST_PAGE_CAPACITY,
						  "replay page %d over capacity", p);
					sum += count[p];
				}
				CHECK(sum == n, "replay covered %u of %u tuples", sum, n);
			}
			free(start);
			free(count);
			free(used);
		}

		atl_pack_result_free(NULL, &res);
	}

	(void) order_check;
	TestViewFree(&v);
	free(sizes);
}

static void
TestPackGrouping(void)
{
	uint32_t	n = 10000;
	uint32_t	half = n / 2;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult res;
	char		err[256];
	int			rc;
	uint32_t	co_located = 0;

	for (uint32_t i = 0; i < n; i++)
		sizes[i] = TEST_TUPLE_SIZE(100);	/* 104 payload + line pointer */

	TestViewInit(&v, n, 999);
	for (uint32_t i = 0; i < half; i++)
	{
		TestAddEdge(&v, i, i + half, 10.0f);
		/* A little unrelated mass so the seed order is not degenerate */
		TestAddEdge(&v, i, (i + 1) % half, 0.1f);
	}
	rv = TestRowView(&v);

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = n;
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	opts.seed_softmax = 0;
	opts.refine_iterations = 2;
	opts.top_affinity = 4;

	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc == ATL_OK)
	{
		CheckPackResult(&opts, &res);

		for (uint32_t i = 0; i < half; i++)
		{
			if (res.page_assignment[i] == res.page_assignment[i + half])
				co_located++;
		}
		CHECK(co_located >= (uint32_t) (0.98 * (double) half),
			  "only %u / %u affinity pairs co-located", co_located, half);

		{
			float		ls = atl_locality_score(&rv, res.page_assignment,
												n, opts.top_affinity);

			CHECK(ls > 0.0f, "locality score not positive (%.3f)", (double) ls);
		}

		atl_pack_result_free(NULL, &res);
	}

	TestViewFree(&v);
	free(sizes);
}

static void
TestPackZeroAffinityDensity(void)
{
	uint32_t	n = 10000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult res;
	char		err[256];
	int			rc;
	uint32_t	per_page = (uint32_t) (TEST_PAGE_CAPACITY / TEST_TUPLE_SIZE(100));
	uint32_t	expected = (n + per_page - 1) / per_page;

	for (uint32_t i = 0; i < n; i++)
		sizes[i] = TEST_TUPLE_SIZE(100);

	TestViewInit(&v, n, 7);
	rv = TestRowView(&v);

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = n;
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	opts.seed_softmax = 0;
	opts.refine_iterations = 2;
	opts.top_affinity = 4;

	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc == ATL_OK)
	{
		CheckPackResult(&opts, &res);
		CHECK(res.n_pages == expected,
			  "zero-affinity packing used %u pages, expected %u",
			  res.n_pages, expected);
		atl_pack_result_free(NULL, &res);
	}

	TestViewFree(&v);
	free(sizes);
}


static void
TestPackZeroAffinityVariableSizes(void)
{
	uint32_t	n = 5000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult res;
	char		err[256];
	int			rc;

	for (uint32_t i = 0; i < n; i++)
		sizes[i] = TEST_TUPLE_SIZE(100 + (i * 37) % 17 * 40);

	TestViewInit(&v, n, 3);
	rv = TestRowView(&v);

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = n;
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	opts.seed_softmax = 0;
	opts.refine_iterations = 0;
	opts.top_affinity = 4;

	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc == ATL_OK)
	{
		CheckPackResult(&opts, &res);
		/* Greedy fill must not degenerate to one page per tuple */
		CHECK(res.n_pages < n / 2,
			  "zero-affinity variable-size packing used %u pages for %u tuples",
			  res.n_pages, n);
		atl_pack_result_free(NULL, &res);
	}

	TestViewFree(&v);
	free(sizes);
}


static void
TestPackDeterminism(void)
{
	uint32_t	n = 2000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult a;
	AtlPackResult b;
	char		erra[256];
	char		errb[256];
	int			rca;
	int			rcb;

	for (uint32_t i = 0; i < n; i++)
		sizes[i] = TEST_TUPLE_SIZE(80 + (i * 29) % 400);

	TestViewInit(&v, n, 42);
	for (uint32_t i = 0; i < n; i++)
	{
		TestAddEdge(&v, i, (i * 11 + 5) % n, 1.0f + (float) (i % 3));
		TestAddEdge(&v, i, (i * 17 + 7) % n, 0.5f);
	}
	rv = TestRowView(&v);

	memset(&opts, 0, sizeof(opts));
	opts.n_tuples = n;
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	opts.seed_softmax = 0;		/* deterministic seed choice */
	opts.refine_iterations = 2;
	opts.top_affinity = 8;

	rca = atl_pack(NULL, &rv, &opts, &a, erra, sizeof(erra));
	rcb = atl_pack(NULL, &rv, &opts, &b, errb, sizeof(errb));
	CHECK(rca == ATL_OK && rcb == ATL_OK, "atl_pack failed: %s / %s",
		  erra, errb);
	if (rca == ATL_OK && rcb == ATL_OK)
	{
		CHECK(a.n_pages == b.n_pages, "page count not deterministic");
		CHECK(memcmp(a.order, b.order, (size_t) n * sizeof(uint32_t)) == 0,
			  "write order not deterministic");
		CHECK(memcmp(a.page_assignment, b.page_assignment,
					 (size_t) n * sizeof(int32_t)) == 0,
			  "page assignment not deterministic");
		atl_pack_result_free(NULL, &a);
		atl_pack_result_free(NULL, &b);
	}

	TestViewFree(&v);
	free(sizes);
}

static void
TestPackEdgeCases(void)
{
	size_t		sizes[] = {12, 8156, 12};
	uint32_t	order[] = {0, 1, 2};
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions opts;
	AtlPackResult res;
	char		err[256];
	int			rc;

	/* n == 0 */
	TestViewInit(&v, 3, 1);
	rv = TestRowView(&v);
	memset(&opts, 0, sizeof(opts));
	opts.tuple_sizes = sizes;
	opts.page_capacity = TEST_PAGE_CAPACITY;
	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK && res.n_tuples == 0 && res.order == NULL,
		  "empty universe handling wrong");

	/* A tuple exactly filling a page, surrounded by tiny ones */
	opts.n_tuples = 3;
	opts.refine_iterations = 0;
	opts.seed_softmax = 0;
	rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc == ATL_OK)
	{
		CheckPackResult(&opts, &res);
		atl_pack_result_free(NULL, &res);
	}
	TestViewFree(&v);

	/* Oversized tuple must be rejected by the caller contract */
	{
		size_t		bad[] = {TEST_PAGE_CAPACITY + 4};
		TestView	v2;

		TestViewInit(&v2, 1, 1);
		rv = TestRowView(&v2);
		opts.n_tuples = 1;
		opts.tuple_sizes = bad;
		rc = atl_pack(NULL, &rv, &opts, &res, err, sizeof(err));
		CHECK(rc == ATL_ERR_INVALID, "oversized tuple rc=%d", rc);
		TestViewFree(&v2);
	}

	(void) order;
}

/* ----------------------------------------------------------------
 * Size-neutral assembly
 * ---------------------------------------------------------------- */

/* Permutation, exact page count, non-empty pages, PageAddItem gate. */
static void
CheckAssembleResult(const AtlAssembleOptions *aopts,
					const AtlAssembleResult *res)
{
	uint8_t    *seen;
	uint32_t	n = aopts->n_tuples;

	CHECK(res->n_pages == aopts->target_pages,
		  "assembly used %u pages, target is %u",
		  res->n_pages, aopts->target_pages);
	CHECK(res->n_tuples == n, "assembly n_tuples mismatch");
	if (res->n_pages != aopts->target_pages || res->order == NULL ||
		res->page_start == NULL || res->page_assignment == NULL)
		return;

	seen = (uint8_t *) calloc(n > 0 ? n : 1, 1);
	if (seen == NULL)
	{
		fprintf(stderr, "out of memory\n");
		exit(2);
	}

	CHECK(res->page_start[0] == 0, "first page does not start at 0");
	for (uint32_t p = 0; p < res->n_pages; p++)
	{
		uint32_t	start = res->page_start[p];
		uint32_t	end = (p + 1 < res->n_pages) ? res->page_start[p + 1] : n;
		size_t		lower = TEST_PAGE_HEADER;
		size_t		upper = 8192 - TEST_PAGE_OPAQUE;
		size_t		used = 0;

		CHECK(start < end, "page %u is empty", p);
		for (uint32_t i = start; i < end; i++)
		{
			uint32_t	id = res->order[i];

			CHECK(id < n, "order[%u]=%u out of range", i, id);
			if (id >= n)
				continue;
			CHECK(!seen[id], "tuple %u appears twice", id);
			seen[id] = 1;
			CHECK(res->page_assignment[id] == (int32_t) p,
				  "tuple %u assigned to page %d, found on page %u",
				  id, res->page_assignment[id], p);
			lower += TEST_ITEMID;
			upper -= TEST_MAXALIGN(aopts->tuple_sizes[id] - TEST_ITEMID);
			used += aopts->tuple_sizes[id];
		}
		CHECK(lower <= upper, "PageAddItem simulation failed on page %u", p);
		CHECK(used == res->page_used[p],
			  "page %u holds %zu bytes, recorded %zu", p, used, res->page_used[p]);
	}
	for (uint32_t i = 0; i < n; i++)
		CHECK(seen[i], "tuple %u is missing from the assembly", i);
	free(seen);
}

static int
RunAssemble(const AtlAssembleOptions *aopts, const AtlRowView *rv,
			AtlAssembleResult *res)
{
	char		err[256];
	int			rc = atl_assemble(NULL, rv, aopts, res, err, sizeof(err));

	CHECK(rc == ATL_OK, "atl_assemble failed for %u target pages: %s",
		  aopts->target_pages, err);
	if (rc == ATL_OK)
		CheckAssembleResult(aopts, res);
	return rc;
}

static uint32_t
TotalBytes(const size_t *sizes, uint32_t n)
{
	size_t		total = 0;

	for (uint32_t i = 0; i < n; i++)
		total += sizes[i];
	return (uint32_t) ((total + TEST_PAGE_CAPACITY - 1) / TEST_PAGE_CAPACITY);
}

/*
 * 800 affinity cliques of 12 tuples (4848 B each: two never share a
 * page) plus 6400 free tuples.  With 5% slack every clique page is
 * topped up with free tuples, so no clique may be cut and the packing
 * locality must survive the assembly unchanged.
 */
static void
TestAssembleGroupsKept(void)
{
	uint32_t	n = 16000;
	uint32_t	n_cliques = 800;
	uint32_t	clique = 12;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions popts;
	AtlPackResult pres;
	AtlAssembleOptions aopts;
	AtlAssembleResult ares;
	AtlAssembleResult bres;
	char		err[256];
	size_t		total = 0;
	float		ls_pack;
	float		ls_asm;
	uint32_t	co_located = 0;
	int			rc;

	for (uint32_t i = 0; i < n; i++)
	{
		sizes[i] = TEST_TUPLE_SIZE(396);	/* 400 + line pointer */
		total += sizes[i];
	}

	TestViewInit(&v, n, 77);
	for (uint32_t c = 0; c < n_cliques; c++)
	{
		uint32_t	base = c * clique;

		for (uint32_t a = 0; a < clique; a++)
		{
			for (uint32_t b = a + 1; b < clique; b++)
				TestAddEdge(&v, base + a, base + b, 10.0f);
		}
	}
	rv = TestRowView(&v);

	memset(&popts, 0, sizeof(popts));
	popts.n_tuples = n;
	popts.tuple_sizes = sizes;
	popts.page_capacity = TEST_PAGE_CAPACITY;
	popts.seed_softmax = 0;
	popts.refine_iterations = 2;
	popts.top_affinity = clique;	/* MAX_EDGES = 12 + 1 */

	rc = atl_pack(NULL, &rv, &popts, &pres, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc != ATL_OK)
	{
		TestViewFree(&v);
		free(sizes);
		return;
	}
	ls_pack = atl_locality_score(&rv, pres.page_assignment, n, popts.top_affinity);

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = n;
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	aopts.pack_order = pres.order;
	aopts.pack_page_start = pres.page_start;
	aopts.n_pack_pages = pres.n_pages;
	aopts.target_pages = (uint32_t) ((total + (size_t) (0.95 * TEST_PAGE_CAPACITY) - 1) /
									 (size_t) (0.95 * TEST_PAGE_CAPACITY));

	rc = RunAssemble(&aopts, &rv, &ares);
	if (rc == ATL_OK)
	{
		CHECK(ares.n_groups == n_cliques, "found %u groups, expected %u",
			  ares.n_groups, n_cliques);
		CHECK(ares.n_free == n - n_cliques * clique, "found %u free tuples, expected %u",
			  ares.n_free, n - n_cliques * clique);
		CHECK(ares.n_splits == 0, "%d groups were peeled although free tuples suffice",
			  ares.n_splits);
		CHECK(ares.n_evictions == 0, "%d weakest members were evicted", ares.n_evictions);

		for (uint32_t c = 0; c < n_cliques; c++)
		{
			int32_t		page = ares.page_assignment[c * clique];
			int			whole = 1;

			for (uint32_t a = 1; a < clique; a++)
			{
				if (ares.page_assignment[c * clique + a] != page)
					whole = 0;
			}
			if (whole)
				co_located++;
		}
		CHECK(co_located == n_cliques, "only %u of %u cliques share a page",
			  co_located, n_cliques);

		ls_asm = atl_locality_score(&rv, ares.page_assignment, n, popts.top_affinity);
		CHECK(fabsf(ls_asm - ls_pack) <= 1e-4f * (ls_pack + 1.0f),
			  "locality changed from %.3f to %.3f", ls_pack, ls_asm);

		/* same input, same plan */
		rc = atl_assemble(NULL, &rv, &aopts, &bres, err, sizeof(err));
		CHECK(rc == ATL_OK, "second atl_assemble failed: %s", err);
		if (rc == ATL_OK)
		{
			CHECK(memcmp(ares.order, bres.order, (size_t) n * sizeof(uint32_t)) == 0,
				  "assembly order not deterministic");
			CHECK(memcmp(ares.page_start, bres.page_start,
						 (size_t) ares.n_pages * sizeof(uint32_t)) == 0,
				  "assembly page starts not deterministic");
			atl_assemble_result_free(NULL, &bres);
		}
		atl_assemble_result_free(NULL, &ares);
	}

	atl_pack_result_free(NULL, &pres);
	TestViewFree(&v);
	free(sizes);
}

/* Variable sizes, 30% free tuples, several slack levels. */
static void
TestAssembleMixed(void)
{
	uint32_t	n = 20000;
	uint32_t	hot = n * 7 / 10;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions popts;
	AtlPackResult pres;
	AtlAssembleOptions aopts;
	AtlAssembleResult ares;
	char		err[256];
	size_t		total = 0;
	int			dense;
	int			rc;

	for (uint32_t i = 0; i < n; i++)
	{
		uint32_t	s = 40 + (uint32_t) (rand() % 1200);

		if (i % 997 == 0)
			s = 7700 + (uint32_t) (rand() % 300);
		sizes[i] = TEST_TUPLE_SIZE(s);
		if (sizes[i] > TEST_PAGE_CAPACITY)
			sizes[i] = TEST_PAGE_CAPACITY;
		total += sizes[i];
	}

	TestViewInit(&v, n, 12345);
	for (uint32_t i = 0; i < hot; i++)
	{
		TestAddEdge(&v, i, (i * 7 + 3) % hot, 1.0f + (float) (i % 5));
		TestAddEdge(&v, i, (i * 13 + 11) % hot, 1.0f);
	}
	rv = TestRowView(&v);

	memset(&popts, 0, sizeof(popts));
	popts.n_tuples = n;
	popts.tuple_sizes = sizes;
	popts.page_capacity = TEST_PAGE_CAPACITY;
	popts.seed_softmax = 10;
	popts.refine_iterations = 3;
	popts.top_affinity = 8;

	rc = atl_pack(NULL, &rv, &popts, &pres, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc != ATL_OK)
	{
		TestViewFree(&v);
		free(sizes);
		return;
	}

	dense = atl_plan_pages(sizes, pres.order, n, TEST_PAGE_CAPACITY,
						   NULL, NULL, NULL, 0);
	CHECK(dense > 0, "replay planning failed");

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = n;
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	aopts.pack_order = pres.order;
	aopts.pack_page_start = pres.page_start;
	aopts.n_pack_pages = pres.n_pages;

	/* as dense as a replay, 5% slack, 12% slack */
	for (int pass = 0; pass < 3; pass++)
	{
		double		util = pass == 0 ? 1.0 : (pass == 1 ? 0.95 : 0.88);

		aopts.target_pages = pass == 0 ? (uint32_t) dense
			: (uint32_t) ((total + (size_t) (util * TEST_PAGE_CAPACITY) - 1) /
						  (size_t) (util * TEST_PAGE_CAPACITY));
		rc = RunAssemble(&aopts, &rv, &ares);
		if (rc == ATL_OK)
		{
			CHECK(ares.n_groups + ares.n_free <= n, "group/free accounting broken");
			atl_assemble_result_free(NULL, &ares);
		}
	}

	atl_pack_result_free(NULL, &pres);
	TestViewFree(&v);
	free(sizes);
}

/* Every row has affinity: the pages can only be filled by peeling. */
static void
TestAssembleNoFree(void)
{
	uint32_t	n = 4000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions popts;
	AtlPackResult pres;
	AtlAssembleOptions aopts;
	AtlAssembleResult ares;
	char		err[256];
	size_t		total = 0;
	int			dense;
	int			rc;

	for (uint32_t i = 0; i < n; i++)
	{
		sizes[i] = TEST_TUPLE_SIZE(80 + (i * 29) % 400);
		total += sizes[i];
	}

	TestViewInit(&v, n, 42);
	for (uint32_t i = 0; i < n; i++)
	{
		TestAddEdge(&v, i, (i * 11 + 5) % n, 1.0f + (float) (i % 3));
		TestAddEdge(&v, i, (i * 17 + 7) % n, 0.5f);
	}
	rv = TestRowView(&v);

	memset(&popts, 0, sizeof(popts));
	popts.n_tuples = n;
	popts.tuple_sizes = sizes;
	popts.page_capacity = TEST_PAGE_CAPACITY;
	popts.seed_softmax = 0;
	popts.refine_iterations = 2;
	popts.top_affinity = 8;

	rc = atl_pack(NULL, &rv, &popts, &pres, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc != ATL_OK)
	{
		TestViewFree(&v);
		free(sizes);
		return;
	}
	CHECK((int) pres.n_pages >= (int) TotalBytes(sizes, n),
		  "packing used fewer pages than its bytes need");

	dense = atl_plan_pages(sizes, pres.order, n, TEST_PAGE_CAPACITY,
						   NULL, NULL, NULL, 0);

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = n;
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	aopts.pack_order = pres.order;
	aopts.pack_page_start = pres.page_start;
	aopts.n_pack_pages = pres.n_pages;

	for (int pass = 0; pass < 2; pass++)
	{
		aopts.target_pages = pass == 0 ? (uint32_t) dense
			: (uint32_t) ((total + (size_t) (0.90 * TEST_PAGE_CAPACITY) - 1) /
						  (size_t) (0.90 * TEST_PAGE_CAPACITY));
		rc = RunAssemble(&aopts, &rv, &ares);
		if (rc == ATL_OK)
		{
			CHECK(ares.n_groups * 2 + ares.n_free <= n,
				  "group/free accounting broken (%u groups, %u free)",
				  ares.n_groups, ares.n_free);
			atl_assemble_result_free(NULL, &ares);
		}
	}

	atl_pack_result_free(NULL, &pres);
	TestViewFree(&v);
	free(sizes);
}

/* No affinity at all: pure filler, any page count down to the minimum. */
static void
TestAssembleAllFree(void)
{
	uint32_t	n = 10000;
	size_t	   *sizes = (size_t *) malloc((size_t) n * sizeof(size_t));
	TestView	v;
	AtlRowView	rv;
	AtlPackOptions popts;
	AtlPackResult pres;
	AtlAssembleOptions aopts;
	AtlAssembleResult ares;
	char		err[256];
	int			dense;
	int			rc;

	for (uint32_t i = 0; i < n; i++)
		sizes[i] = TEST_TUPLE_SIZE(100);	/* 108 bytes, 75 per page */

	TestViewInit(&v, n, 7);
	rv = TestRowView(&v);

	memset(&popts, 0, sizeof(popts));
	popts.n_tuples = n;
	popts.tuple_sizes = sizes;
	popts.page_capacity = TEST_PAGE_CAPACITY;
	popts.seed_softmax = 0;
	popts.refine_iterations = 0;
	popts.top_affinity = 4;

	rc = atl_pack(NULL, &rv, &popts, &pres, err, sizeof(err));
	CHECK(rc == ATL_OK, "atl_pack failed: %s", err);
	if (rc != ATL_OK)
	{
		TestViewFree(&v);
		free(sizes);
		return;
	}

	dense = atl_plan_pages(sizes, pres.order, n, TEST_PAGE_CAPACITY,
						   NULL, NULL, NULL, 0);
	CHECK(dense > 0, "replay planning failed");

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = n;
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	aopts.pack_order = pres.order;
	aopts.pack_page_start = pres.page_start;
	aopts.n_pack_pages = pres.n_pages;

	/* minimum, a quarter of that density, one tuple per page */
	for (int pass = 0; pass < 3; pass++)
	{
		aopts.target_pages = pass == 0 ? (uint32_t) dense
			: (pass == 1 ? 4 * (uint32_t) dense - 1 : n);
		rc = RunAssemble(&aopts, &rv, &ares);
		if (rc == ATL_OK)
		{
			CHECK(ares.n_groups == 0 && ares.n_free == n,
				  "all-free input reported %u groups / %u free",
				  ares.n_groups, ares.n_free);
			CHECK(ares.n_splits == 0 && ares.n_evictions == 0,
				  "all-free input needed %u splits / %u evictions",
				  ares.n_splits, ares.n_evictions);
			atl_assemble_result_free(NULL, &ares);
		}
	}

	atl_pack_result_free(NULL, &pres);
	TestViewFree(&v);
	free(sizes);
}

static void
TestAssembleEdgeCases(void)
{
	size_t		sizes[] = {TEST_TUPLE_SIZE(100), TEST_TUPLE_SIZE(200), TEST_TUPLE_SIZE(300)};
	uint32_t	starts[] = {0, 0, 0};
	uint32_t	order[] = {0, 1, 2};
	TestView	v;
	AtlRowView	rv;
	AtlAssembleOptions aopts;
	AtlAssembleResult res;
	char		err[256];
	int			rc;

	TestViewInit(&v, 3, 1);
	TestAddEdge(&v, 0, 1, 1.0f);
	rv = TestRowView(&v);

	memset(&aopts, 0, sizeof(aopts));
	aopts.n_tuples = 3;
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	aopts.pack_order = order;
	aopts.pack_page_start = starts;
	aopts.n_pack_pages = 1;
	aopts.target_pages = 1;

	rc = RunAssemble(&aopts, &rv, &res);
	if (rc == ATL_OK)
		atl_assemble_result_free(NULL, &res);

	/* three pages for three tuples */
	for (uint32_t i = 0; i < 3; i++)
		starts[i] = i;
	aopts.n_pack_pages = 3;
	aopts.target_pages = 3;
	rc = RunAssemble(&aopts, &rv, &res);
	if (rc == ATL_OK)
		atl_assemble_result_free(NULL, &res);

	/* the target cannot hold the bytes */
	starts[0] = 0;
	aopts.n_pack_pages = 1;
	aopts.target_pages = 2;
	sizes[0] = sizes[1] = sizes[2] = TEST_PAGE_CAPACITY;
	rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
	CHECK(rc == ATL_ERR_INVALID, "impossible target accepted (rc=%d)", rc);
	CHECK(res.order == NULL && res.n_pages == 0, "failed call left output");

	/* no target for a non-empty universe */
	sizes[0] = TEST_TUPLE_SIZE(100);
	sizes[1] = TEST_TUPLE_SIZE(200);
	sizes[2] = TEST_TUPLE_SIZE(300);
	aopts.target_pages = 0;
	rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
	CHECK(rc == ATL_ERR_INVALID, "zero target accepted (rc=%d)", rc);

	/* packing that does not start at position 0 */
	aopts.target_pages = 1;
	starts[0] = 1;
	aopts.pack_page_start = starts + 0;
	rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
	CHECK(rc == ATL_ERR_INVALID, "non-tiling packing accepted (rc=%d)", rc);
	starts[0] = 0;
	{
		uint32_t	bad[] = {0, 0, 1};

		aopts.pack_order = bad;
		rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
		CHECK(rc == ATL_ERR_INVALID, "non-permutation packing accepted (rc=%d)", rc);
	}
	TestViewFree(&v);

	/* empty universe */
	memset(&v, 0, sizeof(v));
	rv = TestRowView(&v);
	memset(&aopts, 0, sizeof(aopts));
	aopts.tuple_sizes = sizes;
	aopts.page_capacity = TEST_PAGE_CAPACITY;
	rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
	CHECK(rc == ATL_OK && res.n_pages == 0 && res.order == NULL,
		  "empty universe handling wrong (rc=%d)", rc);
	aopts.target_pages = 1;
	rc = atl_assemble(NULL, &rv, &aopts, &res, err, sizeof(err));
	CHECK(rc == ATL_ERR_INVALID, "target for empty universe accepted (rc=%d)", rc);
	TestViewFree(&v);
}

int
main(void)
{
	printf("ATL packing tests (page capacity %d bytes)\n", TEST_PAGE_CAPACITY);

	TestPlanPagesBasic();
	TestPlanPagesInvalid();
	TestPackRandomPermutation();
	TestPackGrouping();
	TestPackZeroAffinityDensity();
	TestPackZeroAffinityVariableSizes();
	TestPackDeterminism();
	TestPackEdgeCases();
	TestAssembleGroupsKept();
	TestAssembleMixed();
	TestAssembleNoFree();
	TestAssembleAllFree();
	TestAssembleEdgeCases();

	if (failures != 0)
	{
		printf("%d test(s) FAILED\n", failures);
		return 1;
	}

	printf("all ATL packing tests passed\n");
	return 0;
}
