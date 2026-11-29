"""The runners free each item before processing the next one.

A ``for`` loop keeps its previous item bound while the next one is being
computed, so a cine loop's arrays (several GB) used to stay in memory while
the next file was loaded and redacted. ``_run_dataloader`` now empties each
item once the caller asks for the next.
"""
import unittest

import numpy as np

from monai_aegis import dicom_runner, image_runner


def pipeline(data):
    d = dict(data)
    d['pixels'] = np.zeros(1000, dtype=np.float32)    # stands in for a volume
    return d


class TestItemsReleased(unittest.TestCase):

    def check(self, runner):
        seen = []
        data_list = [{'image': f'file{i}.dcm'} for i in range(3)]
        for item in runner._run_dataloader(data_list, pipeline, num_workers=0):
            # The current item is complete while the caller works on it...
            self.assertIn('pixels', item)
            self.assertTrue(item['image'].startswith('file'))
            # ...and every earlier one has already been emptied.
            self.assertTrue(all(len(prev) == 0 for prev in seen))
            seen.append(item)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(len(item) == 0 for item in seen))   # the last one too, once the loop ends
        self.assertEqual(data_list, [{'image': f'file{i}.dcm'} for i in range(3)])  # inputs untouched

    def test_dicom_runner(self):
        self.check(dicom_runner)

    def test_image_runner(self):
        self.check(image_runner)

    def test_pipeline_errors_still_reach_the_caller(self):
        def failing(data):
            raise RuntimeError('boom')
        for item in dicom_runner._run_dataloader([{'image': 'bad.dcm'}], failing, num_workers=0):
            self.assertIn('boom', item['error'])


if __name__ == "__main__":
    unittest.main()
