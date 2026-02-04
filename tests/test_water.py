#!/usr/bin/env python3
"""
Tests for water simulation physics and rendering.
"""

import numpy as np
import pytest

from likwid.water_ascii import (
    step_shallow_water,
    compute_dt,
    drop_water,
    push_momentum,
    add_wave,
    apply_spout,
    terrain_flat,
    terrain_bowl,
    terrain_slope,
    terrain_ridge,
    terrain_random,
    get_terrain,
    shader_water_height,
    shader_waves,
    shader_water_flow,
    shader_water_combined,
    WaterConfig,
    WaterSimulation,
    TERRAIN_PRESETS,
    SHADER_MODES,
)


class TestTerrain:
    """Tests for terrain generation."""

    def test_terrain_flat_is_zero(self):
        """Flat terrain should be all zeros."""
        t = terrain_flat(20, 30)
        assert t.shape == (20, 30)
        assert np.all(t == 0.0)

    def test_terrain_bowl_shape(self):
        """Bowl terrain should be highest at edges, lowest at center."""
        t = terrain_bowl(20, 30)
        assert t.shape == (20, 30)
        # Center should be lower than corners
        center = t[10, 15]
        corners = [t[0, 0], t[0, -1], t[-1, 0], t[-1, -1]]
        assert all(center < c for c in corners)

    def test_terrain_slope_decreases(self):
        """Slope terrain should decrease from left to right."""
        t = terrain_slope(20, 30)
        assert t.shape == (20, 30)
        # Each column should have same value
        assert np.allclose(t[0, :], t[10, :])
        # Should decrease left to right
        assert t[0, 0] > t[0, -1]

    def test_terrain_ridge_peak_at_center(self):
        """Ridge terrain should peak at horizontal center."""
        t = terrain_ridge(20, 30)
        assert t.shape == (20, 30)
        center_col = 15
        assert t[10, center_col] > t[10, 0]
        assert t[10, center_col] > t[10, -1]

    def test_terrain_random_varies(self):
        """Random terrain should have variation."""
        t = terrain_random(20, 30)
        assert t.shape == (20, 30)
        assert t.std() > 0  # Has some variation

    def test_get_terrain_all_presets(self):
        """get_terrain should work for all preset names."""
        for name in TERRAIN_PRESETS:
            t = get_terrain(name, 15, 25)
            assert t.shape == (15, 25)
            assert t.dtype == np.float32


class TestShallowWaterPhysics:
    """Tests for shallow water equation solver."""

    def test_step_preserves_shapes(self):
        """Step should preserve all field shapes."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.5
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        b = terrain_flat(H, W)

        h_new, hu_new, hv_new = step_shallow_water(h, hu, hv, b, dt=0.1, dx=1.0)

        assert h_new.shape == (H, W)
        assert hu_new.shape == (H, W)
        assert hv_new.shape == (H, W)

    def test_still_water_stays_still(self):
        """Water at rest on flat terrain should stay nearly still."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.5
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        b = terrain_flat(H, W)

        h_new, hu_new, hv_new = step_shallow_water(h, hu, hv, b, dt=0.1, dx=1.0)

        # Water should remain approximately still (small boundary effects)
        assert np.abs(hu_new[5:-5, 5:-5]).max() < 0.1
        assert np.abs(hv_new[5:-5, 5:-5]).max() < 0.1

    def test_water_flows_downhill(self):
        """Water on a slope should flow downhill (positive x direction)."""
        H, W = 20, 40
        h = np.ones((H, W), dtype=np.float32) * 0.3
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        b = terrain_slope(H, W)  # High on left, low on right

        # Run several steps
        for _ in range(20):
            h, hu, hv = step_shallow_water(h, hu, hv, b, dt=0.05, dx=1.0, g=2.0)

        # Momentum should be generally rightward (positive x)
        assert hu[5:-5, 5:-5].mean() > 0

    def test_water_conserved_closed_boundary(self):
        """Total water mass should be approximately conserved."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.5
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        b = terrain_bowl(H, W)

        initial_mass = h.sum()

        for _ in range(10):
            h, hu, hv = step_shallow_water(h, hu, hv, b, dt=0.05, dx=1.0, drain=False)

        final_mass = h.sum()

        # Mass should be conserved within ~5% (some numerical diffusion)
        assert abs(final_mass - initial_mass) / initial_mass < 0.05

    def test_drain_removes_water(self):
        """Drain mode should remove water from bottom boundary."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.5
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        b = terrain_flat(H, W)

        initial_mass = h.sum()

        for _ in range(30):
            h, hu, hv = step_shallow_water(h, hu, hv, b, dt=0.1, dx=1.0, drain=True)

        final_mass = h.sum()

        # Water should have decreased
        assert final_mass < initial_mass

    def test_non_negative_depth(self):
        """Water depth should never go negative."""
        H, W = 20, 30
        h = np.random.rand(H, W).astype(np.float32) * 0.5 + 0.1
        # Use momentum proportional to depth (realistic conditions)
        hu = np.random.randn(H, W).astype(np.float32) * 0.1 * h
        hv = np.random.randn(H, W).astype(np.float32) * 0.1 * h
        b = terrain_bowl(H, W)  # Use stable bowl terrain

        for _ in range(20):
            h, hu, hv = step_shallow_water(h, hu, hv, b, dt=0.05, dx=1.0)

        # Should be non-negative (NaN handling ensures this)
        assert np.all(h >= 0.0)
        assert not np.any(np.isnan(h))


class TestCFL:
    """Tests for CFL condition computation."""

    def test_compute_dt_positive(self):
        """Computed dt should always be positive."""
        h = np.ones((10, 10), dtype=np.float32) * 0.5
        hu = np.zeros((10, 10), dtype=np.float32)
        hv = np.zeros((10, 10), dtype=np.float32)

        dt = compute_dt(h, hu, hv, dx=1.0, g=2.0)

        assert dt > 0

    def test_compute_dt_bounded(self):
        """Computed dt should respect max_dt."""
        h = np.ones((10, 10), dtype=np.float32) * 0.01  # Very shallow
        hu = np.zeros((10, 10), dtype=np.float32)
        hv = np.zeros((10, 10), dtype=np.float32)

        dt = compute_dt(h, hu, hv, dx=1.0, g=2.0, max_dt=0.1)

        assert dt <= 0.1

    def test_compute_dt_decreases_with_depth(self):
        """Deeper water should require smaller dt due to faster wave speed."""
        hu = np.zeros((10, 10), dtype=np.float32)
        hv = np.zeros((10, 10), dtype=np.float32)

        h_shallow = np.ones((10, 10), dtype=np.float32) * 0.1
        h_deep = np.ones((10, 10), dtype=np.float32) * 2.0

        dt_shallow = compute_dt(h_shallow, hu, hv, dx=1.0, g=2.0, max_dt=1.0)
        dt_deep = compute_dt(h_deep, hu, hv, dx=1.0, g=2.0, max_dt=1.0)

        assert dt_deep < dt_shallow


class TestWaterInteraction:
    """Tests for water interaction functions."""

    def test_drop_water_adds_mass(self):
        """Dropping water should increase total mass."""
        h = np.zeros((20, 30), dtype=np.float32)

        h_new = drop_water(h, pos_x=15, pos_y=10, amount=1.0, radius=3.0)

        assert h_new.sum() > 0
        assert h_new[10, 15] > h_new[0, 0]  # Peak at drop location

    def test_drop_water_gaussian_shape(self):
        """Water drop should have Gaussian falloff."""
        h = np.zeros((20, 30), dtype=np.float32)

        h_new = drop_water(h, pos_x=15, pos_y=10, amount=1.0, radius=3.0, aspect=1.0)

        # Center should be highest
        center = h_new[10, 15]
        nearby = h_new[10, 17]  # 2 cells away
        far = h_new[10, 25]     # 10 cells away

        assert center > nearby > far

    def test_push_momentum_adds_velocity(self):
        """Pushing momentum should add velocity to water."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.5
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)

        hu_new, hv_new = push_momentum(hu, hv, h, pos_x=15, pos_y=10,
                                        force_x=5.0, force_y=0.0, radius=3.0)

        # Should have positive x-momentum near push point
        assert hu_new[10, 15] > 0

    def test_add_wave_increases_height(self):
        """Adding a wave should increase water height on that side."""
        h = np.ones((20, 30), dtype=np.float32) * 0.3
        hu = np.zeros((20, 30), dtype=np.float32)

        initial_left = h[:, :3].sum()
        h_new, hu_new = add_wave(h.copy(), hu.copy(), 'left', strength=1.0)

        assert h_new[:, :3].sum() > initial_left

    def test_apply_spout_adds_water(self):
        """Spout should add water in top-left area."""
        H, W = 20, 30
        h = np.zeros((H, W), dtype=np.float32)
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        config = WaterConfig()

        h_new, hu_new, hv_new = apply_spout(h, hu, hv, config)

        # Should have added water
        assert h_new.sum() > 0
        # Water should be in top-left area
        assert h_new[:5, :10].sum() > h_new[10:, 20:].sum()

    def test_apply_spout_adds_momentum(self):
        """Spout should add downward and rightward momentum."""
        H, W = 20, 30
        h = np.ones((H, W), dtype=np.float32) * 0.1
        hu = np.zeros((H, W), dtype=np.float32)
        hv = np.zeros((H, W), dtype=np.float32)
        config = WaterConfig()

        h_new, hu_new, hv_new = apply_spout(h, hu, hv, config)

        # Should have positive momentum (downward and rightward)
        assert hv_new[:5, :10].sum() > 0  # Downward
        assert hu_new[:5, :10].sum() > 0  # Rightward


class TestWaterShaders:
    """Tests for ASCII water shader functions."""

    def test_shader_water_height_shape(self):
        """Water height shader should output same shape as input."""
        h = np.random.rand(15, 25).astype(np.float32)
        b = terrain_flat(15, 25)

        result = shader_water_height(h, b)

        assert result.shape == h.shape

    def test_shader_water_height_dry_cells(self):
        """Dry cells should show terrain characters."""
        h = np.zeros((10, 10), dtype=np.float32)  # All dry
        b = np.ones((10, 10), dtype=np.float32) * 0.5

        result = shader_water_height(h, b)

        # Dry cells should not be water characters
        assert result[5, 5] != '~'

    def test_shader_waves_shape(self):
        """Waves shader should output same shape as input."""
        h = np.random.rand(15, 25).astype(np.float32)
        b = terrain_flat(15, 25)

        result = shader_waves(h, b)

        assert result.shape == h.shape

    def test_shader_water_flow_shape(self):
        """Flow shader should output same shape as input."""
        h = np.random.rand(15, 25).astype(np.float32)
        hu = np.random.rand(15, 25).astype(np.float32) * 0.5
        hv = np.random.rand(15, 25).astype(np.float32) * 0.5

        result = shader_water_flow(h, hu, hv)

        assert result.shape == h.shape

    def test_shader_water_flow_dry_empty(self):
        """Dry cells should be empty in flow shader."""
        h = np.zeros((10, 10), dtype=np.float32)
        hu = np.ones((10, 10), dtype=np.float32)
        hv = np.ones((10, 10), dtype=np.float32)

        result = shader_water_flow(h, hu, hv)

        assert np.all(result == ' ')

    def test_shader_combined_shape(self):
        """Combined shader should output same shape as input."""
        h = np.random.rand(15, 25).astype(np.float32)
        hu = np.random.rand(15, 25).astype(np.float32) * 0.5
        hv = np.random.rand(15, 25).astype(np.float32) * 0.5
        b = terrain_bowl(15, 25)

        result = shader_water_combined(h, hu, hv, b)

        assert result.shape == h.shape


class TestWaterSimulation:
    """Tests for WaterSimulation class."""

    def test_initialization(self):
        """Simulation should initialize with correct dimensions."""
        sim = WaterSimulation(30, 50)

        assert sim.height == 30
        assert sim.width == 50
        assert sim.h.shape == (30, 50)
        assert sim.hu.shape == (30, 50)
        assert sim.hv.shape == (30, 50)
        assert sim.b.shape == (30, 50)

    def test_initial_water(self):
        """Simulation should have initial water."""
        sim = WaterSimulation(30, 50)

        assert sim.h.sum() > 0

    def test_reset(self):
        """Reset should restore initial state."""
        sim = WaterSimulation(30, 50)

        # Modify state
        sim.h[:] = 10.0
        sim.hu[:] = 5.0

        sim.reset()

        # Should be restored (not 10.0 and 5.0)
        assert sim.h.max() < 5.0
        assert np.allclose(sim.hu, 0)

    def test_step_changes_state(self):
        """Step should modify simulation state."""
        sim = WaterSimulation(30, 50)

        # Add some momentum
        sim.hu[15, 25] = 2.0
        h_before = sim.h.copy()

        sim.step()

        # State should have changed
        assert not np.allclose(sim.h, h_before)

    def test_cycle_terrain(self):
        """Cycling terrain should change the terrain."""
        sim = WaterSimulation(30, 50)

        b_before = sim.b.copy()
        idx_before = sim.terrain_idx

        sim.cycle_terrain()

        assert sim.terrain_idx != idx_before
        assert not np.allclose(sim.b, b_before)

    def test_cycle_shader(self):
        """Cycling shader should change shader mode."""
        sim = WaterSimulation(30, 50)

        idx_before = sim.current_shader
        sim.cycle_shader()

        assert sim.current_shader != idx_before

    def test_render_produces_characters(self):
        """Render should produce character array."""
        sim = WaterSimulation(30, 50)

        result = sim.render()

        assert result.shape == (30, 50)
        assert result.dtype.kind == 'U'  # Unicode string type

    def test_handle_mouse_adds_water(self):
        """Mouse handler should add water."""
        sim = WaterSimulation(30, 50)

        h_before = sim.h.sum()
        sim.handle_mouse(25, 15)

        assert sim.h.sum() > h_before

    def test_toggle_pause(self):
        """Toggle pause should flip paused state."""
        sim = WaterSimulation(30, 50)

        assert not sim.paused
        sim.toggle_pause()
        assert sim.paused
        sim.toggle_pause()
        assert not sim.paused

    def test_toggle_drain(self):
        """Toggle drain should flip drain state."""
        sim = WaterSimulation(30, 50)

        assert not sim.config.drain
        sim.toggle_drain()
        assert sim.config.drain

    def test_toggle_rain(self):
        """Toggle rain should flip rain state."""
        sim = WaterSimulation(30, 50)

        assert not sim.config.rain
        sim.toggle_rain()
        assert sim.config.rain

    def test_toggle_spout(self):
        """Toggle spout should flip spout state."""
        sim = WaterSimulation(30, 50)

        assert not sim.config.spout
        sim.toggle_spout()
        assert sim.config.spout
        sim.toggle_spout()
        assert not sim.config.spout

    def test_spout_adds_water_over_time(self):
        """With spout enabled, water should accumulate."""
        sim = WaterSimulation(30, 50)
        sim.config.spout = True
        sim.config.auto_sources = False  # Disable other sources

        initial_water = sim.h.sum()
        for _ in range(10):
            sim.step()

        assert sim.h.sum() > initial_water


class TestWaterConfig:
    """Tests for WaterConfig dataclass."""

    def test_default_values(self):
        """Config should have sensible defaults."""
        config = WaterConfig()

        assert config.g > 0
        assert config.friction >= 0
        assert config.dx > 0
        assert config.aspect_ratio > 0
        assert config.drop_amount > 0
        assert config.drop_radius > 0

    def test_custom_values(self):
        """Config should accept custom values."""
        config = WaterConfig(g=5.0, friction=0.1, rain=True)

        assert config.g == 5.0
        assert config.friction == 0.1
        assert config.rain is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
