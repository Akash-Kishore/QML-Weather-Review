# Fixed rules for experiment 5: what does the small-memory gain cost?

Written 23 December 2026, before any cost number was computed. RULES-2-3.md is unchanged.

The only clear gain so far is experiment 2A: a quantum memory with 2, 3 or 4 states against a classical memory with the same number of states.
This experiment does not test that gain again. It uses the same 40 rivers, the same test years and the models already chosen in experiment 2,
so it is a second use of those rivers and is reported as such. Each model is rebuilt by repeating its training. It is used only if it gives the
saved experiment 2 score to within 0.000001 bits.

Score, windows, 95% ranges and the three labels are those of experiment 2 (bits per 3-hour step, lower is better).

## 5A. Circuit size per 3-hour step (no label)
- Direct version: one block that writes the symbol to two extra qubits. Two-qubit gates counted after compiling with Qiskit at its highest setting.
- Measure-and-adapt version: two yes/no measurements in a row on one extra qubit, with later gates chosen from the earlier answers.
- Reported: qubits, two-qubit gates, measurements. The measure-and-adapt version is used below. With no noise it must reproduce the model exactly.

## 5B. How much hardware error can the gain survive?
- Errors: after every two-qubit gate; after every one-qubit gate; wrong reading at every measurement; loss in the waiting memory at every measurement.
- Sweep: error e = 0.0003, 0.001, 0.003, 0.01, 0.03 for two-qubit gates, readings and waiting; one tenth of e for one-qubit gates.
- Three device settings from published figures (one-qubit, two-qubit, reading, waiting):
  - Ion trap: 0.00003, 0.0008, 0.0005, 0.0006. Quantinuum Helios data sheet, version 1.2, 9 June 2026, typical column.
  - Superconducting, good end: 0.0002, 0.0027, 0.004, 0.003. IBM Heron ranges in arXiv 2604.25863, Table I.
  - Superconducting, poor end: 0.0002, 0.016, 0.03, 0.01. Same table.
  The waiting error of the superconducting settings is my estimate: about 2.2 microseconds of reading and feedback against a coherence time of 100 to 350 microseconds.
- The quantum model is not retrained. It is compared with the noise-free classical memory with the same number of states.
- Runs are unlimited here. Label for each size and each error setting.

## 5C. How many circuit runs does one forecast need?
- On a real device the memory reaches the state for the observed history only in runs whose measured symbols match that history. All other runs are thrown away.
- One forecast: start fresh, replay the last h steps, keep the matching runs, and use their next symbol as samples.
- Budgets: 100, 1,000, 10,000, 100,000, 1,000,000 and 10,000,000 runs per forecast. Settings: no error, ion trap, superconducting good end.
- Forecast = (count + a x training share) / (kept runs + a). For each river, size, setting and budget, h (0-8, 10, 12, 14, 16, 20, 24) and a (1, 4, 16)
  are chosen on the validation years. Counts are drawn at random once per forecast.
- Compared with the exact classical memory with the same number of states and the full history. Label for each size, setting and budget.
- Main number: the smallest budget with the label "helps", for 2 states and no error.
- Generating new river sequences needs no matching: one run gives one sequence. This is stated, not tested.

## 5D. Is it still a gain on an ordinary computer?
- Following a d-state quantum memory on an ordinary computer means storing d x d - 1 numbers, against d - 1 for a d-state classical memory.
- Same stored numbers: quantum 2, 3, 4 states (3, 8, 15 numbers) against classical 4, 9, 16 states (3, 8, 15 numbers).
- The classical memories with 9 and 16 states are new. They are trained exactly like the others: 20 starts, 1,500 steps, then EM, start chosen on validation years.
- Label for each size.

## 5E. Run time (no label)
- Measured on this computer with nothing else heavy running, one thread: time per forecast step, and training time for 20 starts, for each memory.
- Device time per forecast = runs x steps x published time per step. It is a lower bound: preparation between runs is left out. No published step time was found for the ion trap, so none is given.

Code is finished on the eight development rivers first. The 40 rivers are then run once. Everything is reported, whichever way it goes.
