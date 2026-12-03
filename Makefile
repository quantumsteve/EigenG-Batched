MAKEFILE=
ifeq (x$(TARGET),xCUDA)
	MAKEFILE = Makefile_cuda
endif
ifeq (x$(TARGET),xHIP)
	MAKEFILE = Makefile_hip
endif
ifeq (x$(TARGET),xMETAL)
	MAKEFILE = Makefile_metal
endif
ifeq (x$(MAKEFILE),x)
	MAKEFILE = Makefile_cuda
endif

all:
	make -f $(MAKEFILE)

clean:
	make -f $(MAKEFILE) clean

test:
	make -f $(MAKEFILE) test

bench:
	make -f $(MAKEFILE) bench

probe:
	make -f $(MAKEFILE) probe

test-staged:
	make -f $(MAKEFILE) test-staged

test-async:
	make -f $(MAKEFILE) test-async

test-async-pool:
	make -f $(MAKEFILE) test-async-pool

bench-staged:
	make -f $(MAKEFILE) bench-staged

bench-crossover:
	make -f $(MAKEFILE) bench-crossover

test-routing:
	make -f $(MAKEFILE) test-routing

bench-warm:
	make -f $(MAKEFILE) bench-warm

stress:
	make -f $(MAKEFILE) stress

dylib:
	make -f $(MAKEFILE) dylib

test-julia:
	make -f $(MAKEFILE) test-julia

install:
	make -f $(MAKEFILE) install PREFIX=$(PREFIX)

uninstall:
	make -f $(MAKEFILE) uninstall PREFIX=$(PREFIX)

test-install:
	make -f $(MAKEFILE) test-install PREFIX=$(PREFIX)

test-complex:
	make -f $(MAKEFILE) test-complex

test-complex-staged:
	make -f $(MAKEFILE) test-complex-staged

test-complex-routing:
	make -f $(MAKEFILE) test-complex-routing

reflector-complex:
	make -f $(MAKEFILE) reflector-complex

bench-complex:
	make -f $(MAKEFILE) bench-complex

check:
	make -f $(MAKEFILE) test test-staged test-async test-async-pool \
		test-routing test-complex-routing probe reflector-complex stress test-complex \
		test-complex-staged

