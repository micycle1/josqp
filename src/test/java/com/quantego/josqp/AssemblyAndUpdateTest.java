package com.quantego.josqp;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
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

    @Test
    public void matrixToStringIsDenseOnlyWhenSmall() {
        CSCMatrix small = new CSCMatrix(2, 2, 2, new int[]{0, 1, 2}, new int[]{0, 1}, new double[]{1, 2});
        assertEquals("[1.0, 0.0]\n[0.0, 2.0]\n", small.toString());
        int n = 1_000_000;
        int[] starts = new int[n + 1], indices = new int[n];
        for (int i = 0; i < n; i++) { starts[i + 1] = i + 1; indices[i] = i; }
        String text = new CSCMatrix(n, n, n, starts, indices, new double[n]).toString();
        assertTrue(text.startsWith("CSCMatrix 1000000 x 1000000, nnz=1000000\n(0, 0) = 0.0\n"));
        assertTrue(text.endsWith("... 999900 more entries\n"));
    }

    @Test
    public void fusedScalingMatchesSeparatePassesExactly() {
        Random random = new Random(5);
        CSCMatrixBuilder builder = new CSCMatrixBuilder();
        for (int k = 0; k < 400; k++) builder.set(random.nextInt(30), random.nextInt(20), random.nextGaussian());
        builder.set(29, 19, 1);
        CSCMatrix separate = builder.build(false), fused = builder.build(false);
        double[] left = random.doubles(30).toArray(), right = random.doubles(20).toArray();
        double[] rows = new double[30], cols = new double[20], fusedRows = new double[30], fusedCols = new double[20];
        LinAlg.mat_premult_diag(separate, left);
        LinAlg.mat_postmult_diag(separate, right);
        LinAlg.mat_inf_norm_rows(separate, rows);
        LinAlg.mat_inf_norm_cols(separate, cols);
        LinAlg.mat_scale_diag(fused, left, right);
        LinAlg.mat_inf_norm_rows_cols(fused, fusedRows, fusedCols);
        assertArrayEquals(separate.Ax, fused.Ax);
        assertArrayEquals(rows, fusedRows);
        assertArrayEquals(cols, fusedCols);
    }

    @Test
    public void tokenizerMatchesRegularExpressionSplit() {
        for (String line : new String[]{"", "ROWS", " N  obj", "\tx1\tr1  2.5 ", "RHS  ", "a b c d e f g h i j",
                "    x  a 1 b 2 c 3 d 4 e 5", "a\u000Bb\fc\rd", "a\u00a0b c"})
            assertArrayEquals(line.split("\\s+"), Parser.tokenize(line), "'" + line + "'");
        assertArrayEquals(new String[]{""}, Parser.tokenize("   "));
    }

    private static OSQP.Data read(String text) throws IOException {
        Path file = Files.createTempFile("josqp", ".qps");
        try {
            Files.write(file, text.getBytes("UTF-8"));
            return Parser.readQmps(file.toString()).getData();
        } finally {
            Files.delete(file);
        }
    }

    @Test
    public void rowNamedLikeABoundRowStaysAConstraint() throws IOException {
        // The bound row of x used to be registered under the name "x_bnd" and replaced this row.
        // The whitespace-only line used to fail with an ArrayIndexOutOfBoundsException.
        OSQP.Data d = read("NAME T\nROWS\n N  obj\n G  x_bnd\nCOLUMNS\n    x  obj  1  x_bnd  2\n   \n"
                + "RHS\n    RHS  x_bnd  6\nBOUNDS\n UP BND  x  10\nENDATA\n");
        assertEquals(2, d.getM());
        assertArrayEquals(new int[]{0, 1}, d.A.Ai);
        assertArrayEquals(new double[]{2, 1}, d.A.Ax);
        assertArrayEquals(new double[]{6, 0}, d.l);
        assertEquals(10, d.u[1]);
    }

    @Test
    public void unknownBoundColumnIsReported() {
        assertThrows(IllegalArgumentException.class, () -> read("NAME T\nROWS\n N  obj\n G  c\n"
                + "COLUMNS\n    x  obj  1  c  2\nBOUNDS\n UP BND  y  10\nENDATA\n"));
    }

    private static OSQP.Settings tight() {
        OSQP.Settings settings = new OSQP.Settings();
        settings.eps_abs = 1e-9;
        settings.eps_rel = 1e-9;
        return settings;
    }

    /** min x^2 + y^2 - 2x - 4y subject to x + y <= 2, 0 <= x, y <= 5; solution (0.5, 1.5). */
    private static Model solvedModel() {
        Model model = new Model();
        model.addVariables(2, null, new double[]{5, 5});
        model.setQuadraticCost(new int[]{0, 1}, new int[]{0, 1}, new double[]{1, 1});
        model.setLinearCost(new int[]{0, 1}, new double[]{-2, -4});
        int row = model.addCtr(Model.Constraint.Type.LEQ, 2);
        model.setLhs(row, 0, 1);
        model.setLhs(row, 1, 1);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertEquals(0.5, model.getSolution(0), 1e-6);
        return model;
    }

    @Test
    public void rewritingUnchangedValuesSchedulesNoUpdate() {
        Model model = solvedModel();
        OSQP solver = model._solver;
        model.setQbj(0, 0, 1);
        model.setQuadraticCost(new int[]{1}, new int[]{1}, new double[]{1});
        model.setObj(0, -2);
        model.setLinearCost(new int[]{1}, new double[]{-4});
        model.setLhs(2, 0, 1);
        model.setLb(0, 0);
        model.setUb(0, 5);
        model.setConstraintBounds(2, -OSQP.OSQP_INFTY, 2);
        model.setSense(true);
        model.setSense(false);
        assertFalse(model._newA || model._newP || model._newQ || model._newL || model._newU || model._newSense);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertSame(solver, model._solver);

        model.setLhs(2, 0, 2); // 2x + y <= 2 -> (0.2, 1.6)
        assertTrue(model._newA);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertEquals(0.2, model.getSolution(0), 1e-6);
        assertEquals(1.6, model.getSolution(1), 1e-6);
        assertSame(solver, model._solver);
    }

    @Test
    public void failedRebuildCanBeCorrected() {
        Model model = solvedModel();
        model.setQbj(0, 1, 10); // new nonzero and indefinite: the rebuild fails
        assertThrows(IllegalStateException.class, () -> model.solve(tight()));
        model.setQbj(0, 1, 0);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertEquals(0.5, model.getSolution(0), 1e-6);
        assertEquals(1.5, model.getSolution(1), 1e-6);
    }

    @Test
    public void setRhsOnABoundRowAlsoPublishesTheResetUpperBound() {
        // setRhs on a >= row resets its upper bound, so both vectors have to reach the solver.
        Model model = new Model();
        model.addVariables(1, null, new double[]{5});
        model.setQbj(0, 0, 1);
        model.setObj(0, -20);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertEquals(5, model.getSolution(0), 1e-6);
        model.setRhs(0, 1);
        assertEquals(OSQP.Status.SOLVED, model.solve(tight()));
        assertEquals(10, model.getSolution(0), 1e-6);
    }
}
