#include <assert.h>
#include <assert.h>
#include <iostream>
#include <vector>
#include <cmath>

// Function to check if any two numbers in the vector are closer than the given threshold
bool has_close_elements(const std::vector<float>& numbers, float threshold) {
    for (size_t i = 0; i < numbers.size(); ++i) {
        for (size_t j = i + 1; j < numbers.size(); ++j) {
            if (std::abs(numbers[i] - numbers[j]) < threshold) {
                return true;
            }
        }
    }
    return false;
}

// Function to check the examples and print results
void check_examples() {
    // List of input/output pairs
    struct TestCase {
        std::vector<float> numbers;
        float threshold;
        bool expected;
    };

    TestCase testCases[] = {
        { {1.0f, 2.0f, 3.0f}, 0.5f, false },
        { {1.0f, 2.8f, 3.0f, 4.0f, 5.0f, 2.0f}, 0.3f, true }
    };

    int n_incorrect = 0;

    for (const auto& testCase : testCases) {
        bool result = has_close_elements(testCase.numbers, testCase.threshold);
        if (result != testCase.expected) {
            std::cout << "Warning: Expected " << (testCase.expected ? "true" : "false")
                      << ", got " << (result ? "true" : "false")
                      << " for input " << testCase.numbers << " with threshold " << testCase.threshold << std::endl;
            ++n_incorrect;
        }
    }

    if (n_incorrect == 0) {
        std::cout << "Code passed all the tests" << std::endl;
    } else {
        std::cout << "Number of incorrect tests: " << n_incorrect << std::endl;
    }

    // Assert statement to check if all tests passed
    assert(n_incorrect == 0);
}

int main() {
    check_examples();
    return 0;
}