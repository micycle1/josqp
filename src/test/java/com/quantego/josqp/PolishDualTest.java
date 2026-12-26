package com.quantego.josqp;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Polishing needs the KKT multipliers themselves, not the z_tilde = b + nu/rho used by ADMM. */
public class PolishDualTest {

    private static CSCMatrix scalar(double value) {
        return new CSCMatrix(1, 1, 1, new int[]{0, 1}, new int[]{0}, new double[]{value});
    }

    /** With delta = 1 the system is [5, 2; 2, -1] [x; y] = [7; 1], solved by x = y = 1. */
    @Test
    public void polishSolveReturnsTheMultipliers() {
        LinSys system = new LinSys(scalar(4), scalar(2), 1, null, true);
        double[] expected = {1, 1};

        double[] shared = {7, 1};
        system.solve(shared, shared);
        assertArrayEquals(expected, shared, 1e-14);

        double[] sol = new double[2], rhs = {7, 1};
        system.solve(sol, rhs);
        assertArrayEquals(expected, sol, 1e-14);
        assertArrayEquals(expected, rhs, 1e-14);

        double[] single = {7, 1};
        system.solve(single);
        assertArrayEquals(expected, single, 1e-14);
    }

    @Test
    public void admmSolveRejectsASharedBuffer() {
        LinSys system = new LinSys(scalar(4), scalar(2), 1, new double[]{1}, false);
        double[] shared = {7, 1};
        assertThrows(IllegalArgumentException.class, () -> system.solve(shared, shared));
    }

    /** min 0.5x^2 - 11x subject to 0 <= 10x <= 10 has x = 1 and multiplier 1. */
    @Test
    public void polishedDualIsExact() {
        OSQP.Settings s = new OSQP.Settings();
        s.verbose = false;
        s.scaling = 0;
        s.polish = true;
        s.delta = 0.5; // large enough that refinement cannot hide a wrong multiplier
        s.polish_refine_iter = 20;
        OSQP solver = new OSQP(new OSQP.Data(1, 1, scalar(1), scalar(10),
                new double[]{-11}, new double[]{0}, new double[]{10}, 0), s);
        assertEquals(OSQP.Status.SOLVED, solver.solve());
        assertEquals(1, solver.getInfo().status_polish);
        assertEquals(1, solver.getDualSolution()[0], 1e-12);
    }
}
