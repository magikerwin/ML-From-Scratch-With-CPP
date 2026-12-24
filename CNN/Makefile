CXX=g++
CXXFLAGS=-std=c++17 -O2 -Wall -Wextra -Wpedantic -I../include

all: main

main: main.cpp cnn.hpp ../include/ml/matrix.hpp ../include/ml/optimizers.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o main

run: main
	./main

clean:
	rm -f main
