import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bindcraft.accelerator import OneapiUnavailableError, _disable_oneapi_compilation_cache, _oneapi_compiler_options, _oneapi_devices
from bindcraft.cli import use_campaign_compile_cache
from bindcraft.design_workers import dispatch_design_workers


class OneapiConfidenceMetricsTests(unittest.TestCase):

    def test_pads_confidence_inputs_and_preserves_metric_lengths(self):
        import jax.numpy as jnp
        import numpy as np

        from bindcraft.af.alphafold.common import confidence
        from bindcraft.af2 import alphafold_prediction_metrics

        length = 179
        breaks = np.asarray([2.0, 4.0, 6.0], dtype=np.float32)
        logits = np.zeros((length, length, len(breaks) + 1), dtype=np.float32)
        seq_mask = np.ones((length,), dtype=np.float32)
        interface = np.concatenate((np.zeros((64,), dtype=np.int32), np.ones((115,), dtype=np.int32)))
        outputs = {
            'predicted_aligned_error': {
                'logits': jnp.asarray(logits),
                'breaks': jnp.asarray(breaks),
            }
        }

        with (
            patch('bindcraft.af2._oneapi_devices', return_value=(SimpleNamespace(),)),
            patch(
                'bindcraft.af2.confidence.predicted_tm_score',
                wraps=confidence.predicted_tm_score,
            ) as tm_score,
        ):
            metrics = alphafold_prediction_metrics(
                outputs, jnp.asarray(seq_mask), jnp.asarray(interface)
            )

        self.assertEqual(
            [call.args[0].shape[0] for call in tm_score.call_args_list], [192, 192]
        )
        self.assertEqual(
            [call.kwargs['residue_weights'].shape[0] for call in tm_score.call_args_list],
            [192, 192],
        )
        self.assertEqual(tm_score.call_args_list[1].kwargs['asym_id'].shape[0], 192)
        expected_ptm, _ = confidence.predicted_tm_score(
            logits, breaks, residue_weights=seq_mask, use_jnp=False, return_per_alignment=True
        )
        expected_iptm, expected_per_residue = confidence.predicted_tm_score(
            logits,
            breaks,
            residue_weights=seq_mask,
            asym_id=interface,
            use_jnp=False,
            return_per_alignment=True,
        )
        np.testing.assert_allclose(metrics['ptm'], expected_ptm, rtol=0, atol=1e-6)
        np.testing.assert_allclose(metrics['iptm'], expected_iptm, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            metrics['iptm_per_residue'], expected_per_residue, rtol=0, atol=1e-6
        )
        self.assertEqual(metrics['iptm_per_residue'].shape, (length,))
        self.assertEqual(metrics['pae'].shape, (length, length))


class OneapiDetectionTests(unittest.TestCase):

    @patch.dict('os.environ', {'JAX_PLATFORMS': 'oneapi'})
    @patch('bindcraft.accelerator._local_devices', return_value=(SimpleNamespace(platform='gpu', device_kind='Intel Arc Pro B70'),))
    @patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=True)
    def test_returns_oneapi_devices(self, _installed, _devices):
        self.assertEqual(_oneapi_devices(), _devices.return_value)
        _devices.assert_any_call('oneapi')

    def test_only_applies_oneapi_policy_to_the_selected_backend(self):
        cuda = SimpleNamespace(platform='gpu', device_kind='NVIDIA GeForce RTX 3090')
        oneapi = SimpleNamespace(platform='gpu', device_kind='Intel Arc Pro B70')

        with (
            patch.dict('os.environ', {'JAX_PLATFORMS': ''}),
            patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=True),
            patch(
                'bindcraft.accelerator._local_devices',
                side_effect=lambda backend=None: (oneapi,) if backend == 'oneapi' else (cuda,),
            ),
        ):
            self.assertEqual(_oneapi_devices(), ())
            self.assertIsNone(_oneapi_compiler_options())

        with (
            patch.dict('os.environ', {'JAX_PLATFORMS': ''}),
            patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=True),
            patch(
                'bindcraft.accelerator._local_devices',
                side_effect=lambda backend=None: (oneapi,),
            ),
        ):
            self.assertEqual(_oneapi_devices(), (oneapi,))

        with (
            patch.dict('os.environ', {'JAX_PLATFORMS': 'cuda'}),
            patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=True),
            patch('bindcraft.accelerator._local_devices') as devices,
        ):
            self.assertEqual(_oneapi_devices(), ())
        devices.assert_not_called()

    @patch.dict('os.environ', {'JAX_PLATFORMS': 'oneapi'})
    @patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=False)
    def test_refuses_an_explicit_oneapi_request_without_the_plugin(self, _installed):
        with self.assertRaisesRegex(OneapiUnavailableError, 'oneAPI.*plugin'):
            _oneapi_devices()

    @patch('bindcraft.accelerator._local_devices')
    @patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=False)
    def test_does_not_start_jax_when_plugin_is_absent(self, _installed, devices):
        self.assertEqual(_oneapi_devices(), ())
        devices.assert_not_called()

    @patch('bindcraft.accelerator._local_devices', side_effect=(RuntimeError('oneAPI unavailable'), (SimpleNamespace(platform='cpu'),)))
    @patch('bindcraft.accelerator._oneapi_plugin_installed', return_value=True)
    def test_refuses_cpu_fallback_when_oneapi_plugin_is_installed(self, _installed, _devices):
        with patch.dict('os.environ', {'JAX_PLATFORMS': ''}):
            with self.assertRaisesRegex(OneapiUnavailableError, 'LD_LIBRARY_PATH'):
                _oneapi_devices()

    def test_auto_attention_skips_cudnn_probe_on_oneapi(self):
        from bindcraft.af.accel import supported_attention_backend

        with (
            patch('bindcraft.af.accel._oneapi_devices', return_value=(SimpleNamespace(),)),
            patch('bindcraft.af.accel.jax.nn.dot_product_attention') as probe,
            patch('bindcraft.af.accel.jax.block_until_ready'),
        ):
            self.assertEqual(supported_attention_backend(), 'chunked')
        probe.assert_not_called()

    @patch('bindcraft.accelerator._oneapi_devices', return_value=(SimpleNamespace(platform='oneapi'),))
    def test_disables_command_buffers_for_oneapi_jits(self, _devices):
        self.assertEqual(_oneapi_compiler_options(), {'xla_gpu_enable_command_buffer': ''})

    @patch('bindcraft.accelerator._oneapi_devices', return_value=())
    def test_leaves_non_oneapi_jit_options_unchanged(self, _devices):
        self.assertIsNone(_oneapi_compiler_options())


class OneapiCacheTests(unittest.TestCase):

    def test_disables_persistent_compilation_cache(self):
        import jax

        previous_enabled = jax.config.jax_enable_compilation_cache
        previous_directory = jax.config.jax_compilation_cache_dir
        try:
            jax.config.update('jax_enable_compilation_cache', True)
            jax.config.update('jax_compilation_cache_dir', '/tmp/bindcraft-test-cache')
            _disable_oneapi_compilation_cache()
            self.assertFalse(jax.config.jax_enable_compilation_cache)
            self.assertIsNone(jax.config.jax_compilation_cache_dir)
        finally:
            jax.config.update('jax_compilation_cache_dir', previous_directory)
            jax.config.update('jax_enable_compilation_cache', previous_enabled)

    def test_xpu_compile_does_not_touch_the_persistent_cache_lock(self):
        import os
        import tempfile
        from pathlib import Path

        from bindcraft.af2 import one_worker_compiles

        cache_directory = '/unwritable/cache'
        with (
            patch('bindcraft.af2._oneapi_devices', return_value=(SimpleNamespace(),)),
            patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': cache_directory}),
            patch('os.makedirs', side_effect=PermissionError('persistent cache is disabled')) as make_directory,
            patch('os.open', side_effect=PermissionError('persistent cache is disabled')) as open_file,
        ):
            with one_worker_compiles(('model', 192)) as compiling:
                self.assertTrue(compiling)
        make_directory.assert_not_called()
        open_file.assert_not_called()

        with tempfile.TemporaryDirectory() as cache_directory:
            with (
                patch('bindcraft.af2._oneapi_devices', return_value=()),
                patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': cache_directory}),
            ):
                with one_worker_compiles(('model', 192)) as compiling:
                    self.assertTrue(compiling)
                    self.assertEqual(len(list(Path(cache_directory).glob('*.lock'))), 1)
            self.assertEqual(list(Path(cache_directory).iterdir()), [])


class OneapiWorkerTests(unittest.TestCase):

    @patch('bindcraft.design_workers._disable_oneapi_compilation_cache')
    @patch('bindcraft.design_workers._oneapi_devices', return_value=(SimpleNamespace(platform='gpu'), SimpleNamespace(platform='gpu')))
    def test_rejects_multiple_oneapi_devices(self, _devices, _disable_cache):
        with self.assertRaisesRegex(ValueError, 'one Intel XPU'):
            dispatch_design_workers({}, 'logs')

    @patch('bindcraft.design_workers._disable_oneapi_compilation_cache')
    @patch('bindcraft.design_workers.plan_design_workers')
    @patch('bindcraft.design_workers._oneapi_devices', return_value=(SimpleNamespace(platform='oneapi'),))
    def test_oneapi_uses_one_in_process_worker(self, _devices, plan_workers, disable_cache):
        self.assertIsNone(dispatch_design_workers({'auto_multi_gpu': True}, 'logs'))
        plan_workers.assert_not_called()
        disable_cache.assert_called_once()

    def test_oneapi_startup_failure_is_a_campaign_refusal(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from bindcraft.cli import design

        stderr = StringIO()
        with (
            patch('bindcraft.cli.use_campaign_compile_cache', side_effect=OneapiUnavailableError('Intel XPU unavailable')),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_error,
        ):
            design('settings.json')
        self.assertEqual(exit_error.exception.code, 2)
        self.assertIn('campaign refused:', stderr.getvalue())

    @patch('bindcraft.design_workers._disable_oneapi_compilation_cache')
    @patch('bindcraft.design_workers._oneapi_devices', return_value=(SimpleNamespace(platform='oneapi'),))
    def test_rejects_nvidia_gpu_selection_and_worker_packing(self, _devices, disable_cache):
        for settings in (
            {'gpu_ids': '0'},
            {'workers_per_gpu': 2},
            {'design_workers': 2},
            {'attention_backend': 'cudnn'},
            {'use_cueq': True},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                dispatch_design_workers(settings, 'logs')

    def test_oneapi_memory_budget_uses_xpu_stats_not_nvidia(self):
        from bindcraft.af2 import worker_memory_budget_bytes

        device = SimpleNamespace(memory_stats=lambda: {'bytes_limit': 8})
        with (
            patch('bindcraft.af2._oneapi_devices', return_value=(device,)),
            patch('bindcraft.design_workers.design_gpu_memory_gb') as gpu_memory,
            patch('bindcraft.design_workers.visible_design_gpus') as visible_gpus,
        ):
            self.assertEqual(worker_memory_budget_bytes(), 8)
            gpu_memory.assert_not_called()
            visible_gpus.assert_not_called()

    @patch('bindcraft.design_workers.launch_design_workers', return_value=0)
    @patch('bindcraft.design_workers.plan_design_workers', return_value=[{'gpu': '0', 'card': 0}, {'gpu': '1', 'card': 1}])
    @patch('bindcraft.design_workers._oneapi_devices', return_value=())
    def test_cuda_worker_plan_still_fans_out(self, _devices, plan_workers, launch_workers):
        self.assertEqual(dispatch_design_workers({'auto_multi_gpu': True}, 'logs', worker_command=['python']), 0)
        plan_workers.assert_called_once()
        launch_workers.assert_called_once()

    def test_oneapi_disables_persistent_compile_cache(self):
        with (
            patch('bindcraft.accelerator._oneapi_devices', return_value=(SimpleNamespace(device_kind='Intel Arc Pro B70'),)),
            patch('bindcraft.accelerator._disable_oneapi_compilation_cache') as disable_cache,
            patch('bindcraft.cli.OPERATOR_COMPILATION_CACHE', '/tmp/explicit-cache'),
            patch('bindcraft.cli.subprocess.run') as nvidia_smi,
        ):
            self.assertIsNone(use_campaign_compile_cache('settings.json'))
        disable_cache.assert_called_once()
        nvidia_smi.assert_not_called()


class OneapiKabschTests(unittest.TestCase):

    def test_native_svd_compiles_in_alignment_gradient(self):
        import jax
        import jax.numpy as jnp
        import numpy as np

        from bindcraft.loss import align_binder_coordinates

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        coordinates = jnp.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [2, 1, -1]],
            dtype=jnp.float32,
        )
        rotation = jnp.asarray([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]], dtype=jnp.float32)
        reference = coordinates @ rotation.T + jnp.asarray([2, -3, 1], dtype=jnp.float32)
        weights = jnp.ones((coordinates.shape[0],), dtype=jnp.float32)

        def alignment_loss(points):
            aligned = align_binder_coordinates(points, reference, weights)
            return jnp.square(aligned - reference).sum(), aligned

        (loss, aligned), gradient = jax.jit(
            jax.value_and_grad(alignment_loss, has_aux=True),
        )(coordinates)
        jax.block_until_ready((loss, aligned, gradient))
        np.testing.assert_allclose(np.asarray(aligned), np.asarray(reference), rtol=1e-5, atol=1e-5)
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())


class OneapiMutationTests(unittest.TestCase):

    def test_select_best_sequence_compares_device_losses(self):
        import jax.numpy as jnp

        from bindcraft.protein import Protein, StructurePrediction
        from bindcraft.sequence_optimization import SemigreedySequenceSampler

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        length = 3
        protein = Protein(
            sequence=jnp.eye(20, dtype=jnp.float16)[:length],
            atoms=jnp.zeros((length, 37, 3), dtype=jnp.float16),
            atom_mask=jnp.zeros((length, 37), dtype=bool),
            flags=jnp.zeros((length,), dtype=jnp.uint8),
            residue_index=jnp.arange(length, dtype=jnp.int32),
        )
        prediction = StructurePrediction(
            protein_complex={'binder_0': protein},
            metrics={'plddt': jnp.full((length,), 0.5, dtype=jnp.float32)},
        )
        sampler = SemigreedySequenceSampler()
        sampler.select_best_sequence(jnp.asarray(2.0), {'state': prediction})
        sampler.select_best_sequence(jnp.asarray(1.0), {'state': prediction})
        self.assertEqual(float(sampler.best_design_loss), 1.0)


class OneapiRelaxationTests(unittest.TestCase):

    def test_relaxation_gradient_compiles_without_compiler_options(self):
        import jax.numpy as jnp
        import numpy as np

        from bindcraft.protein import ATOM_INDEX, Protein, relax_protein_complex

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        atoms = jnp.zeros((1, 37, 3), dtype=jnp.float16)
        coordinates = {
            'N': [0.0, 0.0, 0.0],
            'CA': [1.45, 0.0, 0.0],
            'C': [2.4, 1.3, 0.0],
            'O': [2.2, 2.4, 0.0],
        }
        atom_mask = jnp.zeros((1, 37), dtype=bool)
        for name, position in coordinates.items():
            atoms = atoms.at[0, ATOM_INDEX[name]].set(jnp.asarray(position, dtype=jnp.float16))
            atom_mask = atom_mask.at[0, ATOM_INDEX[name]].set(True)
        protein = Protein(
            sequence=jnp.ones((1, 20), dtype=jnp.float16) / 20,
            atoms=atoms,
            atom_mask=atom_mask,
            flags=jnp.zeros((1,), dtype=jnp.uint8),
            residue_index=jnp.zeros((1,), dtype=jnp.int32),
        )
        relaxed = relax_protein_complex({'binder': protein}, {'steps': 1})
        self.assertTrue(np.isfinite(np.asarray(relaxed['binder'].atoms)).all())


class OneapiLossTests(unittest.TestCase):

    def test_best_contact_mean_compiles_at_campaign_length(self):
        import jax
        import jax.numpy as jnp

        from bindcraft.loss import best_contact_mean

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        length = 160
        values = jnp.arange(length * length, dtype=jnp.float32).reshape(length, length)
        mask = jnp.broadcast_to(jnp.arange(length) % 4 != 0, values.shape)
        row_start = jnp.arange(length, dtype=jnp.float32) * length
        expected_results = (
            (1, (row_start + 1) / 1.0001),
            (2, (2 * row_start + 3) / 2.0001),
            (float('inf'), (120 * row_start + 9600) / 120.0001),
        )
        for contact_count, expected in expected_results:
            with self.subTest(contact_count=contact_count):
                operation = jax.jit(lambda distances, valid: best_contact_mean(distances, contact_count, valid))
                result = operation(values, mask)
                jax.block_until_ready(result)
                self.assertEqual(result.shape, (length,))
                self.assertTrue(bool(jnp.allclose(result, expected)))


class OneapiProteinFeaturesTests(unittest.TestCase):

    def test_nearest_neighbors_compile_for_large_batched_input(self):
        import haiku as hk
        import jax
        import jax.numpy as jnp
        import numpy as np

        from bindcraft.mpnn.modules import ProteinFeatures

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        length, batch_size, neighbor_count = 643, 32, 48
        positions = jnp.arange(length, dtype=jnp.float32)
        coordinates = jnp.stack((positions, jnp.zeros_like(positions), jnp.zeros_like(positions)), axis=-1)
        coordinates = jnp.broadcast_to(coordinates, (batch_size, length, 3))
        mask = jnp.ones((batch_size, length), dtype=jnp.float32)

        def nearest_neighbors(points, residue_mask):
            return ProteinFeatures(
                edge_features=1,
                node_features=1,
                top_k=neighbor_count,
            )._get_edge_idx(points, residue_mask)

        transformed = hk.transform(nearest_neighbors)
        params = transformed.init(jax.random.PRNGKey(0), coordinates, mask)
        operation = jax.jit(
            lambda points, residue_mask: transformed.apply(
                params,
                jax.random.PRNGKey(1),
                points,
                residue_mask,
            ),
        )
        result = np.asarray(operation(coordinates, mask))
        distances = np.sqrt(
            np.abs(np.arange(length)[:, None] - np.arange(length)[None, :]) ** 2 + 1e-6,
        )
        selected_distances = np.take_along_axis(
            np.broadcast_to(distances, (batch_size, length, length)),
            result,
            axis=-1,
        )
        expected = np.sort(distances, axis=-1)[:, :neighbor_count]
        self.assertEqual(result.shape, (batch_size, length, neighbor_count))
        np.testing.assert_allclose(
            np.sort(selected_distances, axis=-1),
            np.broadcast_to(expected, (batch_size, length, neighbor_count)),
            rtol=1e-6,
            atol=1e-6,
        )


class OneapiProteinMPNNTests(unittest.TestCase):

    def test_batched_decoding_order_compiles_at_643_residues(self):
        import jax
        import jax.numpy as jnp
        import numpy as np

        from bindcraft.proteinmpnn import proteinmpnn_input_features

        devices = _oneapi_devices()
        if not devices:
            self.skipTest('requires an available oneAPI device')
        batch_size, length = 32, 643
        atoms = jnp.zeros((length, 37, 3), dtype=jnp.float16)
        resolved_mask = jnp.ones((length,), dtype=jnp.float32)
        residue_index = jnp.arange(length, dtype=jnp.int32)
        chain_indices = jnp.zeros((length,), dtype=jnp.int32)
        fixed_mask = jnp.zeros((length,), dtype=bool)
        sequence = jax.nn.one_hot(jnp.zeros((length,), dtype=jnp.int32), 20)
        temperature = jnp.asarray(0.1, dtype=jnp.float32)
        keys = jax.random.split(jax.random.PRNGKey(0), batch_size)
        operation = jax.jit(
            jax.vmap(
                lambda key: proteinmpnn_input_features(
                    atoms,
                    resolved_mask,
                    residue_index,
                    chain_indices,
                    fixed_mask,
                    sequence,
                    temperature,
                    key,
                )['decoding_order'],
            ),
        )
        orders = np.asarray(operation(keys))
        self.assertEqual(orders.shape, (batch_size, length))
        np.testing.assert_array_equal(
            np.sort(orders, axis=-1),
            np.broadcast_to(np.arange(length), orders.shape),
        )


if __name__ == '__main__':
    unittest.main()
