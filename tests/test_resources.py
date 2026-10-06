import unittest

from core1.runtime import config, resource_failure


class ResourceTests(unittest.TestCase):
    def test_transient_pressure_is_allowed_but_sustained_pressure_stops(self):
        settings = config()
        self.assertIsNone(resource_failure(settings, 1, 2, 10, None))
        self.assertIsNone(resource_failure(settings, 3, 2, 10, 4))
        self.assertEqual(resource_failure(settings, 8, 2, 10, 5), "Sustained system swap growth exceeded limit")

    def test_each_hard_resource_limit_stops_a_run(self):
        settings = config()
        self.assertEqual(resource_failure(settings, 601, 2, 10, None), "Run timeout")
        self.assertEqual(resource_failure(settings, 1, 4.1, 10, None), "Worker RSS limit exceeded")
        self.assertEqual(resource_failure(settings, 1, 2, 3, None), "Insufficient disk headroom")
