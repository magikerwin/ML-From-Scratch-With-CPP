CXX=g++
CXXFLAGS=-std=c++17 -O2 -Wall -Wextra -Wpedantic

all: main

main: main.cpp multivar_linear_regression.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o main

run: main
	./main

clean:
	rm -f main