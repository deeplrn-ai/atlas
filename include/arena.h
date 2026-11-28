// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_ARENA_H
#define ATLAS_ARENA_H

#include <sys/mman.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
	void* base;
	size_t capacity;
	size_t offset;
	size_t epoch;
} Arena;

#define ALIGN_TO_POW2(n, p) (((uintptr_t)n + ((uintptr_t)p - 1)) & (~((uintptr_t)p - 1)))

static inline Arena* arena_init(size_t capacity) {
	Arena* out = (Arena*)malloc(sizeof(Arena));

	void* mapping = mmap(NULL, capacity, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mapping == MAP_FAILED) return NULL;

	out->base = mapping;
	out->capacity = capacity;
	out->offset = 0;
	out->epoch = 0;

	return out;
}

static inline void* arena_alloc_aligned(Arena* arena, size_t size, size_t alignment) {
	uintptr_t raw = (uintptr_t)arena->base + arena->offset;
	uintptr_t aligned = ALIGN_TO_POW2(raw, alignment);
	size_t padding = aligned - raw;
	size_t new_offset = arena->offset + padding + size;

	if (new_offset > arena->capacity) {
		fprintf(stderr, "Alloc exceeds arena capacity\n");
		return NULL;
	}

	arena->offset = new_offset;

	return (void*)aligned;
}

static inline void* arena_alloc(Arena* arena, size_t size) {
	return arena_alloc_aligned(arena, size, _Alignof(max_align_t));
}

static inline void arena_reset(Arena* arena) {
	arena->offset = 0;
	arena->epoch++;
}

static inline int arena_destroy(Arena* arena) {
	if (arena != NULL) {
		int destructor = munmap(arena->base, arena->capacity);
		if (destructor == -1) {
			fprintf(stderr, "Error freeing arena map\n");
			return 1;
		}
		free(arena);
	}
	return 0;
}

#endif
