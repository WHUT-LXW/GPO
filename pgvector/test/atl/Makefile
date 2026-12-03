CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -std=c99 -Wall -Wextra -Werror -I../../src $(SANITIZE)

all: atlpack_test

atlpack_test: atlpack_test.c ../../src/atlpack.c ../../src/atlpack.h
	$(CC) $(CFLAGS) -o $@ atlpack_test.c ../../src/atlpack.c -lm

# Sanitized run: make check SANITIZE="-fsanitize=address,undefined"
check: atlpack_test
	./atlpack_test

clean:
	rm -f atlpack_test

.PHONY: all check clean
