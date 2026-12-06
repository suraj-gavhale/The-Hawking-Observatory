# Hawking Observatory · C++17 simulator

From the repository root, compile the native executable and run an ensemble. This example writes trajectory snapshots and individual emissions to separate CSV files.

```sh
c++ -O3 -std=c++17 cpp/hawking_sim.cpp -o hawking_sim
./hawking_sim --paths 1000 --times 0,1,4,12 --channels inf --seed 126 --events emissions.csv > snapshots.csv
python cpp/test_native.py
```

Each snapshot records the trajectory index, observation time, remaining energy, cumulative emission count and internal state. The emission file records the channel, released energy and internal state before and after each emission.

The default thinned clock propagates the hidden state between proposed emissions. Use `--method direct` for Gillespie simulation of each hidden switch as a competing event. Both methods sample event times directly. Use `--channels 8` to keep the first eight channels at their original intensities. The default `--channels inf` draws from the entire tower. Run `./hawking_sim --help` for the parameter names.
