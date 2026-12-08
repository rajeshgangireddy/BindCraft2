import importlib.util
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

LAUNCHER_PATH = Path(__file__).resolve().parents[1] / 'bindcraft.py'
SPEC = importlib.util.spec_from_file_location('bindcraft_launcher', LAUNCHER_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f'Cannot load launcher from {LAUNCHER_PATH}')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class LauncherGpuNoteTests(unittest.TestCase):

    def test_help_and_preset_commands_do_not_query_the_device(self):
        commands = (
            ['design', '-h'],
            ['design', '--help'],
            ['design', '--list-targets'],
            ['design', '--list-modalities'],
            ['design', '--list-properties'],
            ['design', '--list-core'],
            ['design', '--list-settings'],
            ['examples/pdl1.json', '--list-targets'],
            ['design'],
            ['design', 'examples/pdl1.json', '--metadata'],
        )
        with (
            patch.object(launcher, 'missing_dependencies', return_value=()),
            patch.object(launcher, 'run_command_line', return_value=0),
            patch.object(launcher, 'design_gpu_note', return_value='test device') as gpu_note,
        ):
            for arguments in commands:
                with self.subTest(arguments=arguments):
                    self.assertEqual(launcher.main(arguments), 0)
        gpu_note.assert_not_called()

    def test_campaign_with_a_settings_file_reports_the_device(self):
        from bindcraft.accelerator import OneapiUnavailableError

        with (
            patch.object(launcher, 'missing_dependencies', return_value=()),
            patch.object(launcher, 'run_command_line', return_value=0) as run_command,
            patch.object(
                launcher,
                'design_gpu_note',
                side_effect=['test device', OneapiUnavailableError('Intel XPU unavailable')],
            ) as gpu_note,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(launcher.main(['design', 'examples/pdl1.json']), 0)
            self.assertEqual(launcher.main(['design', 'examples/pdl1.json']), 0)
        self.assertEqual(gpu_note.call_count, 2)
        self.assertEqual(run_command.call_count, 2)


if __name__ == '__main__':
    unittest.main()
