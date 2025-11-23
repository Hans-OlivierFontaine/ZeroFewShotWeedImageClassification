import unittest


class MyTestCase(unittest.TestCase):
    def test_something(self):
        import matplotlib.pyplot as plt
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]
        fig, ax = plt.subplots()
        ax.plot(x, y)
        ax.set_xticks(x)
        ax.set_xticks(x[::2])
        plt.show()
        self.assertEqual(True, False)  # add assertion here


if __name__ == '__main__':
    unittest.main()
