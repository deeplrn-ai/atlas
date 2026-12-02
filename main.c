#include "rng.h"
#include <stdio.h>

int main(void) {
	int64_t arr[10];
	rng_seed(42);
	for (size_t i = 0; i < 10; ++i) {
		arr[i] = rand_tern();
		printf("arr[%zu]=%lli\n", i, arr[i]);
	}

	return 0;
}
