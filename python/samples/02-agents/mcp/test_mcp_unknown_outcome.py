import asyncio
import unittest

from mcp_unknown_outcome import ApprovedWrite


class TestApprovedWrite(unittest.IsolatedAsyncioTestCase):
    async def test_lost_response_then_model_reinvocation(self):
        calls = 0

        async def dispatch():
            nonlocal calls
            calls += 1
            raise ConnectionError

        async def lookup():
            return "receipt"

        guard = ApprovedWrite(dispatch, lookup)
        self.assertIn("Outcome unknown", await guard.submit())
        self.assertIn("not retried", await guard.submit())
        self.assertEqual(await guard.status(), "receipt")
        self.assertEqual(await guard.submit(), "receipt")
        self.assertEqual(calls, 1)

    async def test_concurrent_invocations(self):
        calls = 0

        async def dispatch():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0)
            raise ConnectionError

        async def lookup():
            return None

        guard = ApprovedWrite(dispatch, lookup)
        results = await asyncio.gather(guard.submit(), guard.submit())
        self.assertTrue(all("not retried" in result for result in results))
        self.assertEqual(calls, 1)
        self.assertIn("no authoritative result", await guard.status())
        self.assertIn("not retried", await guard.submit())
        self.assertEqual(calls, 1)

    async def test_cancellation_retains_attempt(self):
        started = asyncio.Event()
        calls = 0

        async def dispatch():
            nonlocal calls
            calls += 1
            started.set()
            await asyncio.Event().wait()
            return "unreachable"

        async def lookup():
            raise ConnectionError

        guard = ApprovedWrite(dispatch, lookup)
        task = asyncio.create_task(guard.submit())
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIn("status unavailable", await guard.status())
        self.assertIn("not retried", await guard.submit())
        self.assertEqual(calls, 1)

    async def test_independent_operation_and_success(self):
        calls = 0

        async def dispatch():
            nonlocal calls
            calls += 1
            return "receipt"

        async def lookup():
            return None

        first = ApprovedWrite(dispatch, lookup)
        second = ApprovedWrite(dispatch, lookup)
        self.assertEqual(await first.status(), "Not submitted.")
        self.assertEqual(await first.submit(), "receipt")
        self.assertEqual(await first.submit(), "receipt")
        self.assertEqual(await second.submit(), "receipt")
        self.assertEqual(calls, 2)
