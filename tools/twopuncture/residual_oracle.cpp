// Link against ORIGINAL TwoPunctures.C; never calls Solve/Newton/Save/evolution.
// Usage: residual_oracle TwoPunctureinput.par Ansorg.psid
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "TwoPunctures.h"

typedef std::map<std::string, double> Parameters;

static std::string trim(const std::string &s)
{
    const std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

static double number(const std::string &text)
{
    const std::string s = trim(text);
    char *end = NULL;
    errno = 0;
    const double value = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE)
        throw std::runtime_error("Invalid numeric value: " + s);
    return value;
}

static double required(const Parameters &p, const std::string &key)
{
    const Parameters::const_iterator it = p.find(key);
    if (it == p.end()) throw std::runtime_error("Missing parameter: " + key);
    if (!std::isfinite(it->second)) throw std::runtime_error("Nonfinite parameter: " + key);
    return it->second;
}

static int dimension(const Parameters &p, const std::string &key)
{
    const double value = required(p, key);
    if (value < 2 || value > INT_MAX || std::floor(value) != value)
        throw std::runtime_error("Invalid grid dimension: " + key);
    return static_cast<int>(value);
}

static Parameters read_input(const char *path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("Cannot open input: ") + path);
    Parameters p;
    std::set<std::string> seen;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const std::size_t group = line.find("::"), equal = line.find('=');
        if (group == std::string::npos || equal == std::string::npos || equal < group)
            throw std::runtime_error("Malformed input line: " + line);
        if (trim(line.substr(0, group)) != "ABE") continue;
        const std::string key = trim(line.substr(group + 2, equal - group - 2));
        if (!seen.insert(key).second) throw std::runtime_error("Duplicate input parameter: " + key);
        if (key.compare(0, 3, "TP_") == 0) {
            // Solver selection changes how the field is produced, never the
            // physical parameters or original operator used by this verifier.
            std::string value = trim(line.substr(equal + 1));
            if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
                value = value.substr(1, value.size() - 2);
            const bool valid = key == "TP_preconditioner"
                ? (value == "mini" || value == "relax" || value == "pardiso")
                : (key == "TP_backend" || key == "TP_spectral_backend")
                    && (value == "cpu" || value == "cuda");
            if (!valid) throw std::runtime_error("Invalid solver setting: " + key);
            continue;
        }
        p[key] = number(line.substr(equal + 1));
    }
    return p;
}

struct SavedField {
    Parameters metadata;
    int n1, n2, n3;
    std::vector<double> values;
};

static SavedField read_field(const char *path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("Cannot open field: ") + path);
    SavedField result;
    result.n1 = result.n2 = result.n3 = 0;
    std::string line;
    bool have_data = false;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (line.compare(0, 5, "data ") == 0 || line.compare(0, 5, "data\t") == 0) {
            std::istringstream dims(line);
            std::string data, extra;
            if (!(dims >> data >> result.n1 >> result.n2 >> result.n3) || (dims >> extra))
                throw std::runtime_error("Malformed data dimensions");
            have_data = true;
            break;
        }
        if (line[0] == '#') continue;
        const std::size_t equal = line.find('=');
        if (equal == std::string::npos) throw std::runtime_error("Malformed field metadata");
        const std::string key = trim(line.substr(0, equal));
        if (result.metadata.count(key)) throw std::runtime_error("Duplicate field metadata: " + key);
        result.metadata[key] = number(line.substr(equal + 1));
    }
    if (!have_data || result.n1 < 2 || result.n2 < 2 || result.n3 < 2)
        throw std::runtime_error("Missing or invalid field dimensions");
    const long long plane = static_cast<long long>(result.n1) * result.n2;
    if (plane > INT_MAX / result.n3)
        throw std::runtime_error("Field exceeds original solver integer index range");
    const long long count = plane * result.n3;
    result.values.reserve(static_cast<std::size_t>(count));
    std::string token;
    while (in >> token) {
        if (result.values.size() >= static_cast<std::size_t>(count))
            throw std::runtime_error("Too many field values");
        result.values.push_back(number(token));
    }
    if (result.values.size() != static_cast<std::size_t>(count))
        throw std::runtime_error("Truncated field data");
    return result;
}

static std::string json_string(const std::string &s)
{
    std::ostringstream out;
    out << '"';
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

static std::string json_number(double value)
{
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

int main(int argc, char **argv)
{
    try {
        if (argc != 3) throw std::runtime_error("Usage: residual_oracle TwoPunctureinput.par Ansorg.psid");
        const Parameters p = read_input(argv[1]);
        const SavedField field = read_field(argv[2]);
        const int n1 = dimension(p, "nA"), n2 = dimension(p, "nB"), n3 = dimension(p, "nphi");
        if (n1 != field.n1 || n2 != field.n2 || n3 != field.n3 || n3 % 2 != 0)
            throw std::runtime_error("Input/field dimensions differ, or Fourier dimension is odd");
        const double b = required(p, "b"), tol = required(p, "Newtontol"), admtol = required(p, "admtol");
        const double target_plus = required(p, "Mp"), target_minus = required(p, "Mm");
        const double mp = required(field.metadata, "bhmass1"), mm = required(field.metadata, "bhmass2");
        if (b <= 0 || mp <= 0 || mm <= 0 || tol <= 0 || admtol <= 0)
            throw std::runtime_error("Nonpositive separation, bare mass, or tolerance");
        for (std::size_t i = 0; i < field.values.size(); ++i)
            if (!std::isfinite(field.values[i]))
                throw std::runtime_error("Nonfinite field value at index " + std::to_string(i));

        // Original main rotation: internal x = input y; y = -input x; z = input z.
        TwoPunctures solver(mp, mm, b,
            required(p, "P_plusy"), -required(p, "P_plusx"), required(p, "P_plusz"),
            required(p, "S_plusy"), -required(p, "S_plusx"), required(p, "S_plusz"),
            required(p, "P_minusy"), -required(p, "P_minusx"), required(p, "P_minusz"),
            required(p, "S_minusy"), -required(p, "S_minusx"), required(p, "S_minusz"),
            n1, n2, n3, target_plus, target_minus, admtol, tol, 0);
        std::copy(field.values.begin(), field.values.end(), solver.v.d0);
        solver.F_of_v(1, n1, n2, n3, solver.v, solver.F, solver.u);

        bool finite = true;
        double max_residual = 0.0;
        long double sum_squares = 0.0;
        for (std::size_t i = 0; i < field.values.size(); ++i) {
            const double r = solver.F[i];
            if (!std::isfinite(r)) { finite = false; continue; }
            max_residual = std::max(max_residual, std::fabs(r));
            sum_squares += static_cast<long double>(r) * r;
        }
        // Original public interpolation independently checks ADM quantities.
        const double up = solver.PunctIntPolAtArbitPosition(0, 1, n1, n2, n3, solver.v, b, 0., 0.);
        const double um = solver.PunctIntPolAtArbitPosition(0, 1, n1, n2, n3, solver.v, -b, 0., 0.);
        const double mass_plus = (1. + up) * mp + mp * mm / (4. * b);
        const double mass_minus = (1. + um) * mm + mp * mm / (4. * b);
        const double adm = mp + mm - 4. * b * solver.PunctEvalAtArbitPosition(
            solver.v.d0, 0, 1., 0., 0., 1, n1, n2, n3);
        finite = finite && std::isfinite(mass_plus) && std::isfinite(mass_minus) && std::isfinite(adm);
        const bool mass_target_required = required(p, "mp") < 0 || required(p, "mm") < 0;
        const double mass_error_plus = std::fabs(mass_plus - target_plus);
        const double mass_error_minus = std::fabs(mass_minus - target_minus);
        const bool residual_pass = finite && max_residual <= tol;
        const bool mass_pass = finite && (!mass_target_required ||
            (mass_error_plus <= admtol && mass_error_minus <= admtol));
        const bool pass = residual_pass && mass_pass;
        std::cout << std::boolalpha
            << "{\"oracle\":\"original_TwoPunctures_F_of_v\",\"passed\":" << pass
            << ",\"finite\":" << finite << ",\"points\":" << field.values.size()
            << ",\"grid\":[" << n1 << ',' << n2 << ',' << n3 << ']'
            << ",\"max_abs_scaled_residual\":" << json_number(finite ? max_residual : std::numeric_limits<double>::quiet_NaN())
            << ",\"l2_scaled_residual\":" << json_number(finite ? std::sqrt(static_cast<double>(sum_squares)) : std::numeric_limits<double>::quiet_NaN())
            << ",\"newton_tolerance\":" << json_number(tol)
            << ",\"residual_passed\":" << residual_pass
            << ",\"bare_mass_plus\":" << json_number(mp) << ",\"bare_mass_minus\":" << json_number(mm)
            << ",\"adm_mass_plus\":" << json_number(mass_plus) << ",\"adm_mass_minus\":" << json_number(mass_minus)
            << ",\"total_adm_mass\":" << json_number(adm)
            << ",\"mass_target_required\":" << mass_target_required
            << ",\"mass_error_plus\":" << json_number(mass_error_plus)
            << ",\"mass_error_minus\":" << json_number(mass_error_minus)
            << ",\"adm_tolerance\":" << json_number(admtol)
            << ",\"mass_passed\":" << mass_pass << "}\n";
        return pass ? 0 : 1;
    } catch (const std::exception &e) {
        std::cout << "{\"oracle\":\"original_TwoPunctures_F_of_v\",\"passed\":false,\"error\":"
                  << json_string(e.what()) << "}\n";
        return 2;
    }
}
