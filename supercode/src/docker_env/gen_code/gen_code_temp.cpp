#include <assert.h>
#include <assert.h>
#include <stdio.h>
#include <cmath>
#include <vector>
using namespace std;

// Function to calculate the sum of digits of a number
int sum_of_digits(int num) {
    int sum = 0;
    bool is_negative = num < 0;
    while (num != 0) {
        int digit = num % 10;
        if (is_negative && digit != 0) {
            // Subtract twice the first digit if the number is negative
            sum -= 2 * digit;
        } else {
            sum += digit;
        }
        num /= 10;
    }
    return sum;
}

// Function to count numbers with a positive digit sum
int count_nums(vector<int> n) {
    int count = 0;
    for (int num : n) {
        if (sum_of_digits(num) > 0) {
            count++;
        }
    }
    return count;
}

// Function to check examples and verify the implementation
void check_examples() {
    vector<pair<vector<int>, int>> examples = {
        {{}, 0},
        {{-1, 11, -11}, 1},
        {{1, 1, 2}, 3}
    };

    int n_incorrect = 0;
    for (const auto& example : examples) {
        vector<int> input = example.first;
        int expected_output = example.second;
        int actual_output = count_nums(input);

        if (actual_output != expected_output) {
            printf("Warning: Input: %s, Expected Output: %d, Actual Output: %d\n",
                   input.data(), expected_output, actual_output);
            n_incorrect++;
        }
    }

    if (n_incorrect == 0) {
        printf("code passed all the tests\n");
    } else {
        printf("%d examples returned incorrect output\n", n_incorrect);
    }

    // Assert statement to ensure all tests pass
    assert(n_incorrect == 0);
}

int main() {
    check_examples();
    return 0;
}