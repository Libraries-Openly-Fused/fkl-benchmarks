/* Copyright 2026 Oscar Amoros Huguet

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

// The 100 repetitions behind every timed result of the paper's 2026 experiments: 5 starts of the program, REPETITIONS repetitions in each, and every
// single value kept in a file, <program>_repetitions.csv. No CUDA and no HIP here: every C++ program of the repository can include this file.
//
// One repetition of a pair of versions A and B, timed by one program: one interval of A, then one interval of B (fklb::timePair of
// common/cuda_timing.h and common/hip_timing.h). A version timed alone (the programs of E21, one per library) makes its own series.
// An interval is one call, or one block of back-to-back calls where a call is too short to be timed alone.
//
// The file has one line per value. Its columns:
//   experiment   pipeline, npp, stencil, reduction, crosslib, table3 or attention
//   point        the number of crops; for the attention, the configuration (d64_c0_s512)
//   pair         A|B, the same text on the lines of A and of B; empty when the version is timed alone
//   version      the name of the version in the program's other files
//   repetition   0 to REPETITIONS - 1, inside this start
//   time_ms      the time of the interval divided by its calls, in ms, with all its digits (the shortest text that reads back as the same double)
//   calls        the number of calls in the interval
// The file is made when its first values are written: a run that times nothing leaves none. A run that stops with an error ends the file with an
// INCOMPLETE line (common/csv_writer.h).
#pragma once

#include <common/csv_writer.h>

#include <charconv>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fklb {

constexpr int REPETITIONS = 20;   // in one start of the program

class RepetitionsCsv {
    std::string m_path, m_experiment, m_notes;
    std::optional<CsvWriter> m_csv;

    static std::string allDigits(const double value) {
        char text[64];
        const std::to_chars_result result = std::to_chars(text, text + sizeof(text), value);
        if (result.ec != std::errc()) {
            throw std::runtime_error("RepetitionsCsv: a value does not fit its text");
        }
        return std::string(text, result.ptr);
    }

    void row(const std::string& point, const std::string& pair, const std::string& version, const size_t repetition, const double intervalMs,
             const size_t calls) {
        if (!m_csv) {
            m_csv.emplace(m_path, m_experiment + ": every single repetition",
                          std::initializer_list<const char*>{"experiment", "point", "pair", "version", "repetition", "time_ms", "calls"}, m_notes);
        }
        m_csv->row(m_experiment, point, pair, version, repetition, allDigits(intervalMs / static_cast<double>(calls)), calls);
    }

public:
    // path: <program>_repetitions.csv; experiment: the text of the column; notes: what an interval is, for the header of the file
    RepetitionsCsv(std::string path, std::string experiment, std::string notes)
        : m_path(std::move(path)), m_experiment(std::move(experiment)), m_notes(std::move(notes)) {}

    // The repetitions of a pair, in the order in which they ran: msA[i] and msB[i] are the times of the intervals of repetition i, in ms, and callsA
    // and callsB the calls in an interval
    void pair(const std::string& point, const std::string& versionA, const std::string& versionB, const std::vector<double>& msA,
              const std::vector<double>& msB, const size_t callsA = 1, const size_t callsB = 1) {
        if (msA.size() != msB.size()) {
            throw std::runtime_error("RepetitionsCsv: " + versionA + " and " + versionB + " do not have the same number of repetitions");
        }
        const std::string pairText = versionA + "|" + versionB;
        for (size_t i = 0; i < msA.size(); ++i) {
            row(point, pairText, versionA, i, msA[i], callsA);
            row(point, pairText, versionB, i, msB[i], callsB);
        }
        if (m_csv) m_csv->flush();
    }

    // The repetitions of a version timed alone
    void alone(const std::string& point, const std::string& version, const std::vector<double>& ms, const size_t calls = 1) {
        for (size_t i = 0; i < ms.size(); ++i) {
            row(point, "", version, i, ms[i], calls);
        }
        if (m_csv) m_csv->flush();
    }
};

}  // namespace fklb
