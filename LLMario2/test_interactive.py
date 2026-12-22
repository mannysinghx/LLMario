"""Chat cache, idle window and gated drafting. No model or live worker needed."""
from pathlib import Path
import unittest
from unittest.mock import patch

import backend
import devices
import direct
import personal as pc
import tuning

GiB = 1 << 30


def launch(**changes):
    plan = dict(context=8192, selection="guarded", backend="metal", route="metal", profile="adaptive",
                fallback=False, reduced=False, buffer_budget_bytes=8*GiB, cache_mib=0)
    plan.update(changes)
    cmd = "runtime --parallel 1 --cache-ram 0 --ctx-checkpoints 1".split()
    return cmd, plan


def model(heads):
    return dict(format="gguf", size_bytes=GiB, shape=dict(n_layers=32, n_kv_heads=heads, head_dim=128))


SMALL = model(1)  # 128 MiB of cache at 8192 tokens


def value(cmd, flag):
    return cmd[cmd.index(flag)+1]


class InteractiveTests(unittest.TestCase):
    def apply(self, worker=pc.WORKER, system="posix", model=SMALL, sleep=None, **changes):
        cmd, plan = launch(**changes)
        if sleep:
            cmd += ["--sleep-idle-seconds", sleep]
        with patch.object(direct.os, "name", system):
            direct.interactive(cmd, plan, model, worker)
        return cmd, plan

    def test_cache_stays_inside_the_optional_budget(self):
        for budget, expected in ((8*GiB, 2048), (GiB, 512), (512 << 20, 256), (511 << 20, 0), (0, 0)):
            with self.subTest(budget=budget):
                cmd, plan = self.apply(buffer_budget_bytes=budget)
                self.assertEqual(value(cmd, "--cache-ram"), str(expected))
                self.assertEqual(plan["cache_mib"], expected)
                self.assertLessEqual(expected << 20, budget // 2)

    def test_native_metal_gets_a_shrinking_cache_and_a_gated_draft(self):
        cmd, plan = self.apply()
        self.assertEqual(value(cmd, "--spec-type"), "ngram-simple")
        env = backend.environment({}, plan)
        self.assertEqual(env["LLMARIO_DYNAMIC_KV"], "1")
        self.assertEqual(env["LLMARIO_ADAPTIVE_DECODE"], "1")

    def test_a_draft_is_never_started_without_its_gate(self):
        # Upstream llama-server counts as bundled but has neither switch.
        for changes in (dict(worker=pc.STOCK), dict(backend="cpu-arm", route="cpu"),
                        dict(backend="cpu-x64", route="cpu", system="nt"), dict(route="cpu"),
                        dict(profile="eco"), dict(qwen4_metal=True)):
            with self.subTest(changes=changes):
                cmd, plan = self.apply(**changes)
                self.assertNotIn("--spec-type", cmd)
                self.assertNotIn("LLMARIO_ADAPTIVE_DECODE", backend.environment({}, plan))

    def test_fixed_size_cache_is_smaller_without_pressure_reports(self):
        for changes in (dict(worker=pc.STOCK), dict(backend="cpu-x64", route="cpu", system="nt")):
            with self.subTest(changes=changes):
                cmd, plan = self.apply(**changes)
                self.assertEqual(value(cmd, "--cache-ram"), "1024")
                self.assertNotIn("--sleep-idle-seconds", cmd)
                self.assertNotIn("LLMARIO_DYNAMIC_KV", backend.environment({}, plan))

    def test_tight_or_recovered_launches_are_unchanged(self):
        for changes in (dict(fallback=True), dict(reduced=True), dict(selection="worker"),
                        dict(selection="reference")):
            with self.subTest(changes=changes):
                cmd, plan = self.apply(**changes)
                self.assertEqual(cmd, launch()[0])
        cmd, _ = self.apply(loading="cpu-unpacked", route="cpu")
        self.assertEqual(value(cmd, "--cache-ram"), "0")

    def test_chats_are_only_kept_by_workers_that_stay_awake(self):
        # Sleep frees the model but not the cache, then discards it on waking.
        for changes, sleep, cached in (
                (dict(), "3600", True), (dict(profile="compact", compact_fit=True), "3600", True),
                (dict(profile="compact"), "300", False), (dict(profile="eco"), "300", False),
                (dict(route="cpu"), "300", False)):
            with self.subTest(changes=changes):
                cmd, plan = self.apply(sleep="300", **changes)
                self.assertEqual(value(cmd, "--sleep-idle-seconds"), sleep)
                self.assertEqual(value(cmd, "--cache-ram") != "0", cached)
                self.assertEqual("LLMARIO_DYNAMIC_KV" in backend.environment({}, plan), cached)

    def test_cache_must_hold_the_chat_being_left_and_the_one_restored(self):
        # 8 heads need 1 GiB for two 4096-token chats, whatever the context.
        for budget, context, expected in ((2*GiB, 8192, 1024), (2*GiB-(2 << 20), 8192, 0),
                                          (2*GiB, 32768, 1024), (GiB, 4096, 512)):
            with self.subTest(budget=budget, context=context):
                cmd, _ = self.apply(model=model(8), buffer_budget_bytes=budget, context=context)
                self.assertEqual(value(cmd, "--cache-ram"), str(expected))

    def test_two_slot_jobs_are_unchanged(self):
        cmd, plan = launch()
        cmd[cmd.index("--parallel")+1] = "2"
        expected = list(cmd)
        direct.interactive(cmd, plan, SMALL, pc.WORKER)
        self.assertEqual(cmd, expected)

    def test_inherited_switches_are_cleared(self):
        env = backend.environment(dict(LLMARIO_DYNAMIC_KV="1", LLMARIO_ADAPTIVE_DECODE="1"), {})
        self.assertNotIn("LLMARIO_DYNAMIC_KV", env)
        self.assertNotIn("LLMARIO_ADAPTIVE_DECODE", env)


class DoctorTests(unittest.TestCase):
    def test_lost_accelerator_matches_recovery(self):
        def lost(route="cpu", preference="auto", status="", cards=(), native="cpu-x64"):
            return devices.lost_accelerator(native, route, preference, devices.Inventory(cards, True, "", status))
        self.assertTrue(lost(status="Vulkan probe failed"))
        self.assertTrue(lost(cards=(object(),)))
        self.assertTrue(lost(preference="Vulkan0"))
        self.assertFalse(lost())
        self.assertFalse(lost(preference="cpu", cards=(object(),)))
        self.assertFalse(lost(route="Vulkan0", cards=(object(),)))
        self.assertFalse(lost(native="metal", status="Vulkan probe failed"))


class TuningTests(unittest.TestCase):
    def test_drafted_replies_only_record_prefill(self):
        for drafted in (False, True):
            meter = tuning.Prefill.__new__(tuning.Prefill)
            meter.samples, meter.history, meter.path = {}, [], Path("rates.json")
            meter.track_prefix = True
            if drafted:
                meter.drafted = True
            meter.observe(1200, 0, 100, 1.0, 3.0, "stop")
            meter.observe(8300, 8200, 100, 0.2, 2.0, "stop")
            kinds = {key[0] for key in meter.samples}
            self.assertEqual(kinds, {"p", "c"} if drafted else {"p", "d", "c", "r"})

    def test_restored_chats_do_not_count_as_prompt_speed(self):
        meter = tuning.Prefill.__new__(tuning.Prefill)
        meter.samples, meter.history, meter.path, meter.track_prefix = {}, [], Path("rates.json"), True
        meter.switched = True
        meter.observe(8300, 8200, 100, 0.2, 2.0, "stop")
        meter.observe(2000, 1000, 100, 0.9, 2.0, "stop")
        self.assertEqual(meter.samples, {})
        meter.observe(1200, 0, 1, 1.0, 1.0, "stop")
        self.assertEqual(list(meter.samples), ["p11"])


if __name__ == "__main__":
    unittest.main()
