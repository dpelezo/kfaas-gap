/* MinHash signatures for near-duplicate detection.
 * stdin: one document per line, already lowercased words separated by single spaces.
 * stdout: for each line, K uint32 values (binary, little-endian). Empty or short
 * documents (fewer than SHINGLE words) get all 0xFFFFFFFF and are skipped later. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 128
#define SHINGLE 5

static uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint64_t fnv(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

int main(void) {
    uint64_t seeds[K];
    for (int i = 0; i < K; i++) seeds[i] = splitmix(0xC0FFEEULL + (uint64_t)i * 7919ULL);
    size_t cap = 1 << 20; char *line = malloc(cap);
    size_t wcap = 1 << 16; size_t *starts = malloc(wcap * sizeof(size_t)), *lens = malloc(wcap * sizeof(size_t));
    uint32_t sig[K];
    ssize_t n;
    while ((n = getline(&line, &cap, stdin)) != -1) {
        if (n && line[n - 1] == '\n') line[--n] = 0;
        size_t nw = 0, i = 0;
        while (i < (size_t)n) {
            while (i < (size_t)n && line[i] == ' ') i++;
            if (i >= (size_t)n) break;
            size_t s = i; while (i < (size_t)n && line[i] != ' ') i++;
            if (nw == wcap) { wcap *= 2; starts = realloc(starts, wcap * sizeof(size_t)); lens = realloc(lens, wcap * sizeof(size_t)); }
            starts[nw] = s; lens[nw] = i - s; nw++;
        }
        for (int k = 0; k < K; k++) sig[k] = 0xFFFFFFFFu;
        if (nw >= SHINGLE) {
            for (size_t w = 0; w + SHINGLE <= nw; w++) {
                size_t end = starts[w + SHINGLE - 1] + lens[w + SHINGLE - 1];
                uint64_t h = fnv(line + starts[w], end - starts[w]);
                for (int k = 0; k < K; k++) {
                    uint32_t v = (uint32_t)(splitmix(h ^ seeds[k]) >> 32);
                    if (v < sig[k]) sig[k] = v;
                }
            }
        }
        fwrite(sig, sizeof(uint32_t), K, stdout);
    }
    free(line); free(starts); free(lens);
    if (ferror(stdin)) { fprintf(stderr, "minhash: read error on stdin\n"); return 2; }
    if (fflush(stdout) != 0 || ferror(stdout)) { fprintf(stderr, "minhash: write error\n"); return 3; }
    return 0;
}
