#!/usr/bin/env python3
"""
Tests for fluid simulation physics and rendering.
"""

import numpy as np
import pytest

from likwid.fluid_ascii import (
    bilinear_sample,
    advect,
    advect_maccormack,
    splat,
    compute_divergence,
    pressure_jacobi,
    project,
    compute_vorticity,
    apply_vorticity_confinement,
    step,
    shader_density,
    shader_flow,
    shader_vorticity,
    shader_composite,
    Config,
    DENSITY_RAMP_SHORT,
)


class TestBilinearSample:
    """Tests for bilinear interpolation."""

    def test_integer_coordinates(self):
        """Sampling at integer coordinates returns exact values."""
        field = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        y = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        x = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)

        result = bilinear_sample(field, y, x)

        np.testing.assert_array_almost_equal(result, field)

    def test_midpoint_interpolation(self):
        """Sampling at midpoint returns average of four corners."""
        field = np.array([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        y = np.array([[0.5]], dtype=np.float32)
        x = np.array([[0.5]], dtype=np.float32)

        result = bilinear_sample(field, y, x)

        # Average of 0, 2, 2, 4 = 2.0
        assert result[0, 0] == pytest.approx(2.0)

    def test_boundary_clamping(self):
        """Coordinates outside bounds are clamped."""
        field = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        y = np.array([[0.0]], dtype=np.float32)
        x = np.array([[10.0]], dtype=np.float32)  # Way outside

        result = bilinear_sample(field, y, x)

        # Should clamp to x=1, giving value 2.0
        assert result[0, 0] == pytest.approx(2.0)


class TestAdvection:
    """Tests for advection functions."""

    def test_zero_velocity_no_change(self):
        """With zero velocity, interior cells should not change significantly."""
        field = np.random.rand(10, 10).astype(np.float32)
        u = np.zeros((10, 10), dtype=np.float32)
        v = np.zeros((10, 10), dtype=np.float32)

        result = advect(field, u, v, dt=0.1, aspect=2.0, dissipation=1.0)

        # Interior cells should match closely (edges have boundary effects)
        np.testing.assert_array_almost_equal(
            result[1:-1, 1:-1], field[1:-1, 1:-1], decimal=5
        )

    def test_dissipation_reduces_values(self):
        """Dissipation should reduce field values."""
        field = np.ones((10, 10), dtype=np.float32)
        u = np.zeros((10, 10), dtype=np.float32)
        v = np.zeros((10, 10), dtype=np.float32)

        result = advect(field, u, v, dt=0.1, aspect=2.0, dissipation=0.9)

        assert np.all(result < 1.0)
        assert np.all(result >= 0.9 - 0.01)

    def test_maccormack_preserves_shape(self):
        """MacCormack advection should preserve array shape."""
        field = np.random.rand(20, 30).astype(np.float32)
        u = np.random.rand(20, 30).astype(np.float32) * 0.1
        v = np.random.rand(20, 30).astype(np.float32) * 0.1

        result = advect_maccormack(field, u, v, dt=0.1, aspect=2.0)

        assert result.shape == field.shape


class TestSplat:
    """Tests for Gaussian splat function."""

    def test_splat_adds_value_at_center(self):
        """Splat should add maximum value at the specified position."""
        field = np.zeros((20, 20), dtype=np.float32)

        result = splat(field, pos_x=10, pos_y=10, value=5.0, radius=3.0, aspect=2.0)

        # Maximum should be at or near center
        assert result[10, 10] == pytest.approx(5.0, rel=0.01)

    def test_splat_gaussian_falloff(self):
        """Values should decrease with distance from center."""
        field = np.zeros((20, 20), dtype=np.float32)

        result = splat(field, pos_x=10, pos_y=10, value=1.0, radius=3.0, aspect=1.0)

        # Center value should be highest
        center = result[10, 10]
        edge = result[10, 15]  # 5 cells away

        assert center > edge

    def test_splat_preserves_existing_values(self):
        """Splat should add to existing field, not replace."""
        field = np.ones((10, 10), dtype=np.float32)

        result = splat(field, pos_x=5, pos_y=5, value=1.0, radius=2.0, aspect=2.0)

        # Values should be >= 1 everywhere
        assert np.all(result >= 1.0)


class TestDivergence:
    """Tests for divergence computation."""

    def test_uniform_field_zero_divergence(self):
        """Uniform velocity field should have near-zero divergence."""
        u = np.ones((10, 10), dtype=np.float32)
        v = np.ones((10, 10), dtype=np.float32)

        div = compute_divergence(u, v)

        # Should be very small (edge effects from np.roll)
        assert np.abs(div[2:-2, 2:-2]).max() < 0.01

    def test_expanding_field_positive_divergence(self):
        """Outward-pointing velocity should give positive divergence."""
        H, W = 20, 20
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W / 2, H / 2

        # Velocity pointing outward from center
        u = (x - cx) * 0.1
        v = (y - cy) * 0.1

        div = compute_divergence(u, v)

        # Center region should have positive divergence
        assert div[H//2, W//2] > 0


class TestPressureSolve:
    """Tests for pressure Jacobi solver."""

    def test_zero_divergence_zero_pressure(self):
        """Zero divergence should give near-zero pressure."""
        p = np.zeros((10, 10), dtype=np.float32)
        div = np.zeros((10, 10), dtype=np.float32)

        result = pressure_jacobi(p, div, iterations=30)

        assert np.abs(result).max() < 0.01

    def test_pressure_responds_to_divergence(self):
        """Non-zero divergence should create pressure gradient."""
        p = np.zeros((20, 20), dtype=np.float32)
        div = np.zeros((20, 20), dtype=np.float32)
        div[10, 10] = 1.0  # Point source

        result = pressure_jacobi(p, div, iterations=50)

        # Pressure should be highest near divergence source
        assert result[10, 10] < result[5, 5]  # Negative because div is positive


class TestProjection:
    """Tests for pressure projection."""

    def test_projection_reduces_divergence(self):
        """Projection should reduce velocity divergence."""
        H, W = 20, 20
        u = np.random.rand(H, W).astype(np.float32) * 2 - 1
        v = np.random.rand(H, W).astype(np.float32) * 2 - 1

        # Compute pressure to remove divergence
        div = compute_divergence(u, v)
        p = pressure_jacobi(np.zeros_like(u), div, iterations=50)

        # Project
        u_proj, v_proj = project(u, v, p)

        # New divergence should be smaller
        div_before = np.abs(compute_divergence(u, v)).mean()
        div_after = np.abs(compute_divergence(u_proj, v_proj)).mean()

        assert div_after < div_before

    def test_boundary_conditions(self):
        """Boundaries should have zero normal velocity after projection."""
        u = np.ones((10, 10), dtype=np.float32)
        v = np.ones((10, 10), dtype=np.float32)
        p = np.zeros((10, 10), dtype=np.float32)

        u_proj, v_proj = project(u, v, p)

        # Left/right boundaries: u = 0
        assert np.all(u_proj[:, 0] == 0.0)
        assert np.all(u_proj[:, -1] == 0.0)

        # Top/bottom boundaries: v = 0
        assert np.all(v_proj[0, :] == 0.0)
        assert np.all(v_proj[-1, :] == 0.0)


class TestVorticity:
    """Tests for vorticity computation and confinement."""

    def test_uniform_field_zero_vorticity(self):
        """Uniform velocity should have zero vorticity."""
        u = np.ones((10, 10), dtype=np.float32)
        v = np.ones((10, 10), dtype=np.float32)

        vort = compute_vorticity(u, v)

        # Should be very small
        assert np.abs(vort[2:-2, 2:-2]).max() < 0.01

    def test_rotating_field_nonzero_vorticity(self):
        """Rotating velocity field should have vorticity."""
        H, W = 20, 20
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W / 2, H / 2

        # Counter-clockwise rotation
        u = -(y - cy) * 0.1
        v = (x - cx) * 0.1

        vort = compute_vorticity(u, v)

        # Center should have positive vorticity (CCW)
        assert vort[H//2, W//2] > 0

    def test_vorticity_confinement_preserves_shape(self):
        """Vorticity confinement should preserve array shapes."""
        u = np.random.rand(15, 20).astype(np.float32)
        v = np.random.rand(15, 20).astype(np.float32)
        vort = compute_vorticity(u, v)

        u_new, v_new = apply_vorticity_confinement(u, v, vort, strength=5.0, dt=0.1)

        assert u_new.shape == u.shape
        assert v_new.shape == v.shape


class TestStep:
    """Tests for complete simulation step."""

    def test_step_preserves_shapes(self):
        """Step should preserve all field shapes."""
        H, W = 30, 40
        u = np.zeros((H, W), dtype=np.float32)
        v = np.zeros((H, W), dtype=np.float32)
        p = np.zeros((H, W), dtype=np.float32)
        dye = np.zeros((H, W), dtype=np.float32)
        config = Config()

        u_new, v_new, p_new, dye_new = step(u, v, p, dye, config)

        assert u_new.shape == (H, W)
        assert v_new.shape == (H, W)
        assert p_new.shape == (H, W)
        assert dye_new.shape == (H, W)

    def test_step_with_initial_velocity(self):
        """Step with initial velocity should produce changes."""
        H, W = 20, 20
        u = np.zeros((H, W), dtype=np.float32)
        v = np.zeros((H, W), dtype=np.float32)
        p = np.zeros((H, W), dtype=np.float32)
        dye = np.zeros((H, W), dtype=np.float32)

        # Add a blob of dye and velocity (single point dissipates too fast)
        dye[8:12, 8:12] = 1.0
        u[8:12, 8:12] = 2.0

        config = Config()
        u_new, v_new, p_new, dye_new = step(u, v, p, dye, config)

        # Dye should still exist (possibly spread/moved)
        assert dye_new.sum() > 0
        # Velocity field should have changed due to projection
        assert not np.allclose(u_new, u)


class TestShaders:
    """Tests for ASCII shader functions."""

    def test_density_shader_output_shape(self):
        """Density shader should output same shape as input."""
        field = np.random.rand(10, 15).astype(np.float32)

        result = shader_density(field)

        assert result.shape == field.shape

    def test_density_shader_character_range(self):
        """All output characters should be from the ramp."""
        field = np.random.rand(20, 20).astype(np.float32)
        ramp = DENSITY_RAMP_SHORT

        result = shader_density(field, ramp)

        # All characters should be in the ramp
        ramp_set = set(ramp)
        for row in result:
            for ch in row:
                assert ch in ramp_set

    def test_density_shader_low_value_gives_space(self):
        """Zero field values should give space character."""
        field = np.zeros((5, 5), dtype=np.float32)

        result = shader_density(field, DENSITY_RAMP_SHORT)

        assert np.all(result == ' ')

    def test_density_shader_high_value_gives_dense_char(self):
        """High field values should give dense characters."""
        field = np.ones((5, 5), dtype=np.float32)

        result = shader_density(field, DENSITY_RAMP_SHORT)

        # Last character in ramp
        assert np.all(result == DENSITY_RAMP_SHORT[-1])

    def test_flow_shader_output_shape(self):
        """Flow shader should output same shape as input."""
        u = np.random.rand(10, 15).astype(np.float32)
        v = np.random.rand(10, 15).astype(np.float32)

        result = shader_flow(u, v)

        assert result.shape == u.shape

    def test_flow_shader_zero_velocity_gives_space(self):
        """Zero velocity should give space character."""
        u = np.zeros((5, 5), dtype=np.float32)
        v = np.zeros((5, 5), dtype=np.float32)

        result = shader_flow(u, v, threshold=0.1)

        assert np.all(result == ' ')

    def test_vorticity_shader_output_shape(self):
        """Vorticity shader should output same shape as input."""
        vort = np.random.rand(10, 15).astype(np.float32) * 2 - 1

        result = shader_vorticity(vort)

        assert result.shape == vort.shape

    def test_composite_shader_output_shape(self):
        """Composite shader should output same shape as input."""
        dye = np.random.rand(10, 15).astype(np.float32)
        u = np.random.rand(10, 15).astype(np.float32)
        v = np.random.rand(10, 15).astype(np.float32)

        result = shader_composite(dye, u, v)

        assert result.shape == dye.shape


class TestConfig:
    """Tests for configuration dataclass."""

    def test_default_values(self):
        """Config should have sensible defaults."""
        config = Config()

        assert config.dt > 0
        assert config.pressure_iterations > 0
        assert config.vorticity_strength >= 0
        assert 0 < config.dye_dissipation <= 1.0
        assert 0 < config.velocity_dissipation <= 1.0
        assert config.splat_radius > 0
        assert config.aspect_ratio > 0

    def test_custom_values(self):
        """Config should accept custom values."""
        config = Config(dt=0.05, pressure_iterations=100)

        assert config.dt == 0.05
        assert config.pressure_iterations == 100


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
