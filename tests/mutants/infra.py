"""SimEndpoint infrastructure mutants (Phase 0b reviewer M1-M10 and A1-A6, findings F15 C6).

They prove the conformance, schedule and outbound-hook tests are sensitive to the
simulated network. Targets are whole files: any of their tests may catch a mutant.
"""
from tests.mutants import Mutant

FILE = "tests/sim_endpoint.py"
TARGETS = ("tests/test_sim_conformance.py", "tests/test_virtual_schedule.py", "tests/test_outbound_hook.py")

MUTANTS = [
    Mutant(id='infra_M1', file=FILE, old='            return self._from_server.readable()',
           new='            return False', targets=TARGETS, expect="AssertionError", note='is_readable always False'),
    Mutant(id='infra_M2', file=FILE, old='            async with asyncio.timeout(timeout):',
           new='            async with asyncio.timeout(None):', targets=TARGETS, expect="AssertionError", note='read ignores timeout'),
    Mutant(id='infra_M3', file=FILE, old='begin_completion(self, payload, headers.get("x-giraffe-preflight"))',
           new='begin_completion(self, payload, None)', targets=TARGETS, expect="AssertionError", note='preflight marker dropped'),
    Mutant(id='infra_M4', file=FILE, old='                if close or client_close:',
           new='                if close or client_close or method == "GET":', targets=TARGETS, expect="AssertionError", note='GET never keeps alive'),
    Mutant(id='infra_M5', file=FILE, old='        self._stop.waiters.add(entry)',
           new='        pass', targets=TARGETS, expect="ReadTimeout", note='stop never wakes sim waits'),
    Mutant(id='infra_M6', file=FILE, old='        endpoint = self.endpoints.get((host, port))',
           new='        endpoint = next((e for (h, p), e in self.endpoints.items() if p == port), None)', targets=TARGETS, expect="AssertionError", note='route by port only'),
    Mutant(id='infra_M7', file=FILE, old='        self._from_server.reader_gone = True',
           new='        pass', targets=TARGETS, expect="AssertionError", note='aclose leaves server writable'),
    Mutant(id='infra_M8', file=FILE, old='close = await self._play(scenario.post_other(path), to_client)',
           new='close = await self._play(scenario.post_other("/nope"), to_client)', targets=TARGETS, expect="AssertionError", note='non-completion POST body ignored->404 always'),
    Mutant(id='infra_M9', file=FILE, old='close = await self._play(scenario.get(path), to_client)',
           new='close = await self._play(scenario.get("/nope" if path == "/metrics" else path), to_client)', targets=TARGETS, expect="AssertionError", note='metrics GET 404'),
    Mutant(id='infra_M10', file=FILE, old='            raise BrokenPipeError("client closed the connection")',
           new='            return', targets=TARGETS, expect="AssertionError", note='write after client close silently dropped'),
    Mutant(id='infra_A1a', file=FILE, old='                await asyncio.sleep(0)\n                return await self._from_server.read(max_bytes)',
           new='                return await self._from_server.read(max_bytes)', targets=TARGETS, expect="AssertionError", note='read never checkpoints'),
    Mutant(id='infra_A1b', file=FILE, old='            async with _expire(timeout):\n                await asyncio.sleep(CONNECT_SECONDS)',
           new='            async with _expire(None):\n                await asyncio.sleep(CONNECT_SECONDS)', targets=TARGETS, expect="AssertionError", note='connect ignores timeout'),
    Mutant(id='infra_A1c', file=FILE, old='                await asyncio.sleep(0)\n                if buffer and not self._to_server.eof:',
           new='                if buffer and not self._to_server.eof:', targets=TARGETS, expect="AssertionError", note='write never checkpoints'),
    Mutant(id='infra_A2', file=FILE, old='PIPE_CAPACITY = 64 * 1024',
           new='PIPE_CAPACITY = 1 << 40', targets=TARGETS, expect="AssertionError", note='unbounded pipe'),
    Mutant(id='infra_A2b', file=FILE, old='        self._from_server._wake()  # a server parked',
           new='        pass  # a server parked', targets=TARGETS, expect="AssertionError", note='close does not wake a parked writer'),
    Mutant(id='infra_A3', file=FILE, old='            self._stop.set()\n        finally:',
           new='            self._stop.set()\n            [t.cancel() for t in list(self._tasks)]\n        finally:', targets=TARGETS, expect="RemoteProtocolError", note='exit cancels in-flight tasks'),
    Mutant(id='infra_A4', file=FILE, old='        try:\n            self._stop.set()\n        finally:\n',
           new='        if True:\n            self._stop.set()\n        if True:\n', targets=TARGETS, expect="AssertionError", note='hook restore not in finally'),
    Mutant(id='infra_A5', file=FILE, old='                    await to_client.write(_unsupported(method))\n',
           new='', targets=TARGETS, expect="AssertionError", note='other methods dropped'),
    Mutant(id='infra_A6', file=FILE, old='PORTS = range(1, 1024)',
           new='PORTS = range(49152, 65536)', targets=TARGETS, expect="AssertionError", note='ephemeral ports'),
]
