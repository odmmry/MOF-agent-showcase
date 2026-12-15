/*
 * Deterministic numeric-sampling compatibility with Darwin's BSD rand API.
 * Semantics reference: apple-oss-distributions/Libc, stdlib/FreeBSD/rand.c.
 * Park-Miller recurrence is evaluated in 64 bits, preserving the BSD zero-seed
 * substitution. No seeds, sample counts, radii or input structures are changed.
 *
 * Copyright (c) 1990, 1993 The Regents of the University of California.
 * All rights reserved.
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the University nor the names of its contributors may
 *    be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 * THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS" AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
 * ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#include <stdint.h>

static uint64_t sampler_state = 1;

static int advance(uint64_t *state) {
    if (*state == 0) *state = UINT64_C(123459876);
    *state = (*state * UINT64_C(16807)) % UINT64_C(2147483647);
    return (int)*state;
}

int rand(void) { return advance(&sampler_state); }
void srand(unsigned int seed) { sampler_state = seed; }
int rand_r(unsigned int *seed) {
    uint64_t state = *seed;
    int result = advance(&state);
    *seed = (unsigned int)state;
    return result;
}
