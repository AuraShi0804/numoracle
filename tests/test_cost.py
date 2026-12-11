from experiments.cost import executable_lines, function_loc


def test_loc_excludes_docs_and_counts_shared_helper_once():
    source = '''# module comment
def helper(x):
    """Documentation, not implementation."""
    return x + 1

def ref(x):
    # two calls must not charge helper twice
    return helper(x) + helper(x)
'''
    assert executable_lines(source) == {2, 4, 6, 8}
    assert function_loc(source, 'ref') == (2, 4, ['helper'])
