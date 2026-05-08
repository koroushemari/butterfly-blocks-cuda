.PHONY: all run test clean package

all:
	nvcc fwht.cu -o fwht

run: all
	./fwht

test: all
	./fwht --test

clean:
	rm -f fwht submission.tar

package:
	LC_ALL=C tar -cvf submission.tar fwht.cu Makefile README
