import sys
print('SYSPATH_START')
for p in sys.path:
    print(p)
print('SYSPATH_END')

def test_dummy():
    assert True
