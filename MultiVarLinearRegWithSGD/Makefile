CXX=g++
CXXFLAGS=-std=c++17 -O2 -Wall -Wextra -Wpedantic -I../include

all: main

main: main.cpp multivar_linear_regression.hpp ../include/ml/optimizers.hpp ../include/ml/matrix.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o main

run: main
	./main

clean:
	rm -f main