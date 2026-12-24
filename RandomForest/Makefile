CXX=g++
CXXFLAGS=-std=c++17 -O2 -Wall -Wextra -Wpedantic -I.. -I../include

all: main

main: main.cpp random_forest.hpp ../RegressionTrees/decision_tree.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o main

run: main
	./main

clean:
	rm -f main
