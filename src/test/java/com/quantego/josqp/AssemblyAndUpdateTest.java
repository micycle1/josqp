package com.quantego.josqp;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Duration;
import java.util.Random;

import org.junit.jupiter.api.Test;

/** Sparse assembly, QPS reading and updates that must do no unnecessary work. */
public class AssemblyAndUpdateTest {

    @Test
    public void tripletConversionSortsStablyInShortAndLongColumns() {
        Random random = new Random(11);
        int m = 40, n = 6, nz = 900; // columns far above and below the insertion sort limit
        int[] rows = new int[nz], cols = new int[nz], map = new int[nz];
        double[] values = new double[nz];
        for (int k = 0; k < nz; k++) {
            rows[k] = random.nextInt(m);
            cols[k] = k % 100 == 0 ? random.nextInt(n) : random.nextInt(2) * 3;
            values[k] = k; // identifies the triplet, so stability is visible
        }
        CSCMatrix c = CSCMatrix.triplet_to_csc(m, n, nz, rows, cols, values, map);
        assertEquals(nz, c.Ap[n]);
        for (int j = 0; j < n; j++)
            for (int p = c.Ap[j]; p < c.Ap[j + 1]; p++) {
                int k = (int) c.Ax[p];
                assertEquals(rows[k], c.Ai[p]);
                assertEquals(j, cols[k]);
                assertEquals(p, map[k]);
                if (p > c.Ap[j])
                    assertTrue(c.Ai[p - 1] < c.Ai[p] || (c.Ai[p - 1] == c.Ai[p] && c.Ax[p - 1] < c.Ax[p]));
            }
        CSCMatrix pattern = CSCMatrix.triplet_to_csc(m, n, nz, rows, cols, null, null);
        assertArrayEquals(c.Ai, pattern.Ai);
        assertNull(pattern.Ax);
    }

    @Test
    public void reversedDenseColumnIsNotQuadratic() {
        int nz = 500_000; // insertion sort needs about 10^11 moves here
        int[] rows = new int[nz];
        for (int k = 0; k < nz; k++) rows[k] = nz - 1 - k;
        CSCMatrix c = assertTimeoutPreemptively(Duration.ofSeconds(20),
                () -> CSCMatrix.triplet_to_csc(nz, 1, nz, rows, new int[nz], new double[nz], null));
        for (int p = 0; p < nz; p++) assertEquals(p, c.Ai[p]);
    }
}
