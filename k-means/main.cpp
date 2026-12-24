/* 
k-means clustering is the task of finding groups of 
pointrs in a dataset such that the total variance within
groups is minimized.
 
--> find argmin(sum(xi - ci)^2)

algorithm:

1. init the clusters

iterations {
    2. assign each point to the nearest centroid
    3. redefine the cluster
}

*/

#include <ctime>    // for a random seed
#include <fstream>  // for file reading
#include <sstream>
#include <iostream>
#include <vector>
#include <cmath>    // for pow()
#include <cfloat>   // for DBL_MAX
#include <random>

using namespace std;

struct Point {
    double x, y;
    int cluster;
    double minDistance;

    Point(double _x, double _y) {
        x = _x;
        y = _y;
        cluster = -1;
        minDistance = DBL_MAX;
    }

    double distance(Point p) {
        return pow((this->x - p.x), 2) + pow(this->y - p.y, 2);
    }
};

vector<Point> readCSV(string path) {
    vector<Point> points;
    string line;
    ifstream file(path);
    if (!file.is_open()) {
        cerr << "Failed to open file: " << path << endl;
        return points;
    }

    getline(file, line); // pop header
    while (getline(file, line)) {
        stringstream lineStream(line);

        double x, y;
        string bit;
        getline(lineStream, bit, ',');
        getline(lineStream, bit, ',');
        getline(lineStream, bit, ',');
        getline(lineStream, bit, ',');
        x = stod(bit);
        getline(lineStream, bit, '\n');
        y = stod(bit);
        
        points.push_back(Point(x, y));
    }

    file.close();
    return points;
}

void kMeansClustering(vector<Point> &points, int epochs, int k) {
    if (points.empty() || k <= 0) {
        return;
    }
    int numOfPoints = points.size();
    if (k > numOfPoints) {
        k = numOfPoints;
    }
    
    // 1. init centroids with k-means++
    vector<Point> centroids;
    mt19937 gen(42);
    uniform_int_distribution<size_t> uniformIdx(0, numOfPoints - 1);
    centroids.push_back(points.at(uniformIdx(gen)));
    centroids.back().cluster = 0;

    for (int i=1; i<k; i++) {
        vector<double> dists(numOfPoints, DBL_MAX);
        double totalDist = 0.0;
        for (int p=0; p<numOfPoints; p++) {
            for (const auto &centroid : centroids) {
                double d = points[p].distance(centroid);
                if (d < dists[p]) {
                    dists[p] = d;
                }
            }
            totalDist += dists[p];
        }
        size_t nextIdx = (totalDist == 0.0)
            ? uniformIdx(gen)
            : discrete_distribution<size_t>(dists.begin(), dists.end())(gen);
        centroids.push_back(points.at(nextIdx));
        centroids.back().cluster = i;
    }

    // do some iterations
    for (int e=0; e<epochs; e++) {

        // 2. assign points to a cluster
        bool changed = false;
        for (auto &point : points) {
            int prevCluster = point.cluster;
            point.minDistance = DBL_MAX;
            for (int c=0; c<centroids.size(); c++) {
                double distance = point.distance(centroids[c]);
                if (distance < point.minDistance) {
                    point.minDistance = distance;
                    point.cluster = c;
                }
            }
            if (point.cluster != prevCluster) {
                changed = true;
            }
        }
        if (!changed) {
            cout << "converged at epoch " << e << endl;
            break;
        }

        // 3. redefine centroids
        vector<int> sizeOfEachCluster(k, 0);
        vector<double> sumXOfEachCluster(k, 0);
        vector<double> sumYOfEachCluster(k, 0);
        for (auto point : points) {
            sizeOfEachCluster[point.cluster] += 1;
            sumXOfEachCluster[point.cluster] += point.x;
            sumYOfEachCluster[point.cluster] += point.y;
        }
        for (int i=0; i<centroids.size(); i++) {
            if (sizeOfEachCluster[i] == 0) {
                int farthestIdx = 0;
                for (int p=1; p<numOfPoints; p++) {
                    if (points[p].minDistance > points[farthestIdx].minDistance) {
                        farthestIdx = p;
                    }
                }
                centroids[i].x = points[farthestIdx].x;
                centroids[i].y = points[farthestIdx].y;
            } else {
                centroids[i].x = sumXOfEachCluster[i] / sizeOfEachCluster[i];
                centroids[i].y = sumYOfEachCluster[i] / sizeOfEachCluster[i];
            }
        }

        // 4. write to a file
        ofstream file1;
        file1.open("points_iter_" + to_string(e) + ".csv");
        file1 << "x,y,clusterIdx" << endl;
        for (auto point : points) {
            file1 << point.x << "," << point.y << "," << point.cluster << endl;
        }
        file1.close();
        
        ofstream file2;
        file2.open("centroids_iter_" + to_string(e) + ".csv");
        file2 << "x,y,clusterIdx" << endl;
        for (auto centroid : centroids) {
            file2 << centroid.x << "," << centroid.y << "," << centroid.cluster << endl;
        }
        file2.close();

    }
    
}

int main() {
    // [option 1] load csv
    vector<Point> points = readCSV("./mall_customers.csv");
    // [option 2] 
    // vector<Point> points = {
    //     {12, 39}, {20, 36}, {28, 30}, {18, 52}, {29, 54}, {33, 46}, {24, 55}, {45, 59}, {60, 35}, {52, 70},
    //     {51, 66}, {52, 63}, {55, 58}, {53, 23}, {55, 58}, {53, 23}, {55, 14}, {61, 8}, {64, 19}, {69, 7}, {72, 24}
    // };

    kMeansClustering(points, 100, 6);
}