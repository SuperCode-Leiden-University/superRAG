#include <assert.h>
#undef NDEBUG
#include<assert.h>
#include <assert.h>
#include <assert.h>
#include<stdlib.h>
#include<vector>
#include<string>
#include<assert.h> 
#undef NDEBUG 
using namespace std;

// import libraries
#include<stdlib.h>
#include<vector>
#include<string>
#include<assert.h> 
#undef NDEBUG 
using namespace std;

// define the function based on the instructions
bool below_zero(vector<int> operations){
    int balance = 0;
    for (int op : operations) {
        balance += op;
        if (balance < 0) {
            return true;
        }
    }
    return false;
}

// define the function `check_examples`
void check_examples(){
    vector<pair<vector<int>, bool>> examples = {
        {{1, 2, 3}, false},
        {{1, 2, -4, 5}, true}
    };
    int n_incorrect = 0;
    for (const auto& [operations, expected] : examples) {
        bool result = below_zero(operations);
        if (result != expected) {
            cout << "Warning: Expected " << expected << " but got " << result << " for operations: " << operations << endl;
            n_incorrect++;
        }
    }
    cout << (n_incorrect == 0 ? "code passed all the tests" : to_string(n_incorrect) + " tests failed") << endl;
    assert(n_incorrect == 0);
}

// call `check_examples`
int main(){
    check_examples();
    assert (below_zero({}) == false);
    assert (below_zero({1, 2, -3, 1, 2, -3}) == false);
    assert (below_zero({1, 2, -4, 5, 6}) == true);
    assert (below_zero({1, -1, 2, -2, 5, -5, 4, -4}) == false);
    assert (below_zero({1, -1, 2, -2, 5, -5, 4, -5}) == true);
    assert (below_zero({1, -2, 2, -2, 5, -5, 4, -4}) == true);

    cout << "end of the code" << endl;
    return 0;
}