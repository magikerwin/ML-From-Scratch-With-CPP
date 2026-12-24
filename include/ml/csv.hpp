#ifndef ML_CSV_HPP
#define ML_CSV_HPP

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ml {

inline std::vector<std::vector<std::string>> load_csv(const std::string& path,
                                                      bool has_header = true,
                                                      char delimiter = ',') {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CSV file: " + path);
    }

    std::vector<std::vector<std::string>> rows;
    std::string line;
    bool skip = has_header;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (skip) {
            skip = false;
            continue;
        }
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, delimiter)) {
            fields.push_back(cell);
        }
        rows.push_back(std::move(fields));
    }
    return rows;
}

inline std::vector<std::vector<double>> load_numeric_csv(const std::string& path,
                                                         bool has_header = true,
                                                         char delimiter = ',') {
    const auto text_rows = load_csv(path, has_header, delimiter);
    std::vector<std::vector<double>> numeric_rows;
    numeric_rows.reserve(text_rows.size());
    for (const auto& text_row : text_rows) {
        std::vector<double> values;
        values.reserve(text_row.size());
        for (const auto& cell : text_row) {
            values.push_back(std::stod(cell));
        }
        numeric_rows.push_back(std::move(values));
    }
    return numeric_rows;
}

} // namespace ml

#endif // ML_CSV_HPP
