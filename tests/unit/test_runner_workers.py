"""Every runner mode follows ``runtime.dataloader_num_workers``.

DICOM single-file mode used to pass 0 whatever the config said, while DICOM
series mode and both image modes passed the setting through.
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from monai_aegis import dicom_runner


class TestRunSingleWorkers(unittest.TestCase):

    def run_single_with(self, workers):
        paths = dicom_runner.RunnerPaths(
            config_path='config.yaml', input_dir='in', output_dir='out',
            not_processed_dir='review', pipeline_input_dir='in/dicom',
            dataloader_num_workers=workers,
        )
        with mock.patch.object(dicom_runner, '_build_runner_paths', return_value=({}, None, paths)), \
             mock.patch.object(dicom_runner, 'build_pipeline'), \
             mock.patch.object(dicom_runner, 'discover_dicoms', return_value=[SimpleNamespace(uri='in/dicom/a.dcm')]), \
             mock.patch.object(dicom_runner.reporting, 'GroundTruthAccumulator'), \
             mock.patch.object(dicom_runner, '_run_dataloader', return_value=[]) as run_dataloader:
            dicom_runner.run_single('config.yaml')
        return run_dataloader.call_args.kwargs['num_workers']

    def test_uses_the_configured_workers(self):
        self.assertEqual(self.run_single_with(2), 2)

    def test_default_stays_in_process(self):
        self.assertEqual(self.run_single_with(0), 0)


if __name__ == '__main__':
    unittest.main()
