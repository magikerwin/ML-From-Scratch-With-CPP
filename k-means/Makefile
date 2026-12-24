CXX=g++
CXXFLAGS=-std=c++17 -O2 -Wall -Wextra -Wpedantic

all: main

main: main.cpp kmeans.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o main

run: main
	./main

clean:
	rm -f main points_iter_*.csv centroids_iter_*.csv