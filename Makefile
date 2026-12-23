CC = cc
CFLAGS = -O2 -std=c11 -Wall -Wextra -Iinclude -Iref
LDLIBS = -lm

ENGINE_SRCS = src/data.c src/gemm_neon.c src/loss.c src/model.c \
	src/optim.c src/pmat.c src/rng.c src/rnn_bwd.c src/rnn_fwd.c src/token.c

EQUIV_SRCS = tests/equiv_test.c $(ENGINE_SRCS) ref/signed_rnn.c
FWD_SRCS = tests/fwd_test.c $(ENGINE_SRCS) ref/dense_rnn.c
BENCH_SRCS = tests/bench.c $(ENGINE_SRCS) ref/signed_rnn.c

HEADERS = include/arena.h include/config.h include/data.h include/gemm.h \
	include/loss.h include/model.h include/optim.h include/pmat.h \
	include/rng.h include/rnn.h include/token.h \
	ref/dense_rnn.h ref/signed_rnn.h

EQUIV_BIN = tests/equiv_test
FWD_BIN = tests/fwd_test
BENCH_BIN = tests/bench

.PHONY: all test fwd-test bench clean

all: $(EQUIV_BIN) $(FWD_BIN)

$(EQUIV_BIN): $(EQUIV_SRCS) $(HEADERS)
	$(CC) $(CFLAGS) $(EQUIV_SRCS) $(LDLIBS) -o $@

$(FWD_BIN): $(FWD_SRCS) $(HEADERS)
	$(CC) $(CFLAGS) $(FWD_SRCS) $(LDLIBS) -o $@

test: $(EQUIV_BIN)
	./$(EQUIV_BIN)

fwd-test: $(FWD_BIN)
	./$(FWD_BIN)

$(BENCH_BIN): $(BENCH_SRCS) $(HEADERS)
	$(CC) $(CFLAGS) $(BENCH_SRCS) $(LDLIBS) -o $@

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

clean:
	rm -f $(EQUIV_BIN) $(FWD_BIN) $(BENCH_BIN)
