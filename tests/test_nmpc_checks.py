from cartpole_nmpc import run_checks


def test_cartpole_nmpc_self_checks_pass_with_shared_params():
    assert run_checks()
