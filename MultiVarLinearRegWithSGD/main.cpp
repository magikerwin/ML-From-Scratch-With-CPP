/*
Multivariate linear regression with SGD algorithm:

1. estimate coefficients with SGD
    1.1 init weights
    1.2 get loss
    1.3 update weights and bias
        -- bias = bias - lr * (y_hat - y)
        -- weights = weight - lr * (y_hat - y) * x
2. make predicitons
*/

#include <vector>
#include <iostream>
#include <cmath>

using namespace std;

double predict(
    const vector<double> &xs, 
    const vector<double> &coefficents) {
    
    double prediction = coefficents[0];
    for (int i=0; i<xs.size(); i++) {
        prediction += coefficents[i+1] * xs[i];
    }
    return prediction;
}

vector<double> estimateCoefficientsWithSGD(
    const vector<vector<double>> &trainSet, 
    const double lr, const int numOfEpochs) {
    
    // init weights
    int numOfCoefficents = (trainSet[0].size() - 1) + 1;
    vector<double> coefficents(numOfCoefficents, 0);
    
    for (int e=0; e<numOfEpochs; e++) {
        double sumOfError = 0;
        for (const auto &row : trainSet) {
            vector<double> x(row.begin(), row.end() - 1);
            double label = row.back();
            double prediction = predict(x, coefficents);
            double error = pow(label - prediction, 2);
            sumOfError += error;
            
            // update
            //// bias = bias - lr * (y_hat - y)
            coefficents[0] = coefficents[0] - lr * (prediction - label);
            //// weights = weight - lr * (y_hat - y) * x
            for (int i=1; i<numOfCoefficents; i++) {
                coefficents[i] = coefficents[i] - lr * (prediction - label) * x[i-1];
            }
        }
        
        cout << "epoch: " << e
            << ", error: " << sumOfError << endl;
    }
    
    return coefficents;
}

int main() {
    
    // y = 1 + 2*x1 + 3*x2
    vector<vector<double>> trainSet = {
        {1, 1, 6},
        {2, 1, 8},
        {1, 2, 9},
        {2, 3, 14},
        {3, 2, 13}
    };
    
    double lr = 0.01;
    int numOfEpochs = 1000;
    vector<double> coefficents = estimateCoefficientsWithSGD(trainSet, lr, numOfEpochs);
    cout << "coefficents = {";
    for (size_t i=0; i<coefficents.size(); i++) {
        cout << (i > 0 ? ", " : "") << coefficents[i];
    }
    cout << "}" << endl;
    
    for (const auto &row : trainSet) {
        vector<double> x(row.begin(), row.end() - 1);
        cout << "pred: " << predict(x, coefficents) << ", gt: " << row.back() << endl;
    }
}