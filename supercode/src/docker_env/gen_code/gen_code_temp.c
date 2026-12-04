#include <assert.h>
#include <assert.h>
#include <stdio.h>

// Function to calculate the sum of numbers from 1 to n
int sum_to_n(int n) {
    int sum = 0;
    for (int i = 1; i <= n; i++) {
        sum += i;
    }
    return sum;
}

// Function to check examples and verify the correctness of the sum_to_n function
void check_examples() {
    int examples[][2] = {
        {30, 465},
        {100, 5050},
        {5, 15},
        {10, 55},
        {1, 1}
    };
    int n_incorrect = 0;

    for (int i = 0; i < sizeof(examples) / sizeof(examples[0]); i++) {
        int n = examples[i][0];
        int expected = examples[i][1];
        int result = sum_to_n(n);
        if (result != expected) {
            printf("Warning: For n=%d, expected %d but got %d\n", n, expected, result);
            n_incorrect++;
        }
    }

    if (n_incorrect == 0) {
        printf("Code passed all the tests\n");
    } else {
        printf("%d examples returned incorrect output\n", n_incorrect);
    }

    // Assert statement to check if n_incorrect == 0
    assert(n_incorrect == 0);
}

int main() {
    check_examples();
    return 0;
}