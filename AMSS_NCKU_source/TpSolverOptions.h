#ifndef AMSS_TP_SOLVER_OPTIONS_H
#define AMSS_TP_SOLVER_OPTIONS_H

// Configuration adapter for the standalone initial-data executable. The
// numerical solver keeps its existing environment interface; all selections
// are resolved and checked here before constructing it or allocating a GPU.
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace amss_tp {

struct OptionValue {
  std::string value;
  bool present = false;
};

struct Capabilities {
  bool mini = false, cuda_amg = false, cuda_relax = false;
  bool cuda_spectral = false, pardiso = false, hypre = false, cpu_fftw = false, cpu_jdv_cache = false;
  Capabilities() {
#ifdef AMSS_ENABLE_MINIHYPRE
    mini = true;
#endif
#ifdef AMSS_ENABLE_CUDA_AMG
    cuda_amg = true;
#endif
#ifdef AMSS_ENABLE_CUDA_RELAX
    cuda_relax = true;
#endif
#ifdef AMSS_ENABLE_CUDA_SPECTRAL
    cuda_spectral = true;
#endif
#ifdef HAVE_MKL_PARDISO
    pardiso = true;
#endif
#ifdef AMSS_ENABLE_CPU_FFTW
    cpu_fftw = true;
#endif
#ifdef AMSS_ENABLE_CPU_JDV_CACHE
    cpu_jdv_cache = true;
#endif
  }
};

inline std::string trim(const std::string& text) {
  size_t first = 0, last = text.size();
  while (first < last && std::isspace(static_cast<unsigned char>(text[first]))) ++first;
  while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) --last;
  return text.substr(first, last - first);
}

inline OptionValue environment(const char* name) {
  OptionValue result;
  if (const char* value = std::getenv(name)) {
    result.value = value;
    result.present = true;
  }
  return result;
}

inline void set_environment(const char* name, const std::string& value) {
#ifdef _WIN32
  // The Windows CRT copies the string; _putenv is also available in older
  // MinGW runtimes that do not expose Microsoft's newer _putenv_s.
  const std::string assignment = std::string(name) + "=" + value;
  const int error = _putenv(assignment.c_str());
#else
  const int error = setenv(name, value.c_str(), 1);
#endif
  if (error) throw std::runtime_error(std::string("cannot set ") + name);
}

class SolverOptions {
  std::map<std::string, OptionValue> cli_, file_;
  bool explicit_backend_ = false;
#ifdef HAVE_MKL_PARDISO
  bool explicit_pardiso_ = false;
#endif

  static void validate(const std::string& key, const std::string& value) {
    if (key == "preconditioner") {
      if (value == "mini" || value == "relax" || value == "pardiso" || value == "hypre") return;
      throw std::invalid_argument("preconditioner must be mini, relax, pardiso or hypre");
    }
    if (key == "backend" || key == "spectral-backend") {
      if (value == "cpu" || value == "cuda") return;
      throw std::invalid_argument(key + " must be cpu or cuda");
    }
    throw std::invalid_argument("unknown option " + key);
  }

  static void add(std::map<std::string, OptionValue>& values, const std::string& key,
                  const std::string& value, const std::string& source) {
    validate(key, value);
    if (values[key].present) throw std::invalid_argument("duplicate " + source + " option " + key);
    values[key].value = value;
    values[key].present = true;
  }

  OptionValue explicit_value(const std::string& key, std::string& source) const {
    auto found = cli_.find(key);
    if (found != cli_.end()) { source = "cli"; return found->second; }
    found = file_.find(key);
    if (found != file_.end()) { source = "parfile"; return found->second; }
    return OptionValue{};
  }

public:
  Capabilities capabilities;
  bool help = false, check_only = false;
  std::string preconditioner, backend, spectral_backend;
  std::string preconditioner_source = "default", backend_source = "default", spectral_source = "default";

  void parse_cli(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      std::string argument = argv[i];
      if (argument == "--help" || argument == "-h") {
        if (help) throw std::invalid_argument("duplicate CLI option --help");
        help = true; continue;
      }
      if (argument == "--check-options") {
        if (check_only) throw std::invalid_argument("duplicate CLI option --check-options");
        check_only = true; continue;
      }
      if (argument.compare(0, 2, "--") != 0)
        throw std::invalid_argument("unexpected argument " + argument);
      const size_t equals = argument.find('=');
      const std::string key = argument.substr(2, equals == std::string::npos ? equals : equals - 2);
      if (key != "preconditioner" && key != "backend" && key != "spectral-backend")
        throw std::invalid_argument("unknown CLI option --" + key);
      std::string value;
      if (equals != std::string::npos) value = argument.substr(equals + 1);
      else {
        if (i + 1 >= argc || std::string(argv[i + 1]).compare(0, 2, "--") == 0)
          throw std::invalid_argument("missing value for --" + key);
        value = argv[++i];
      }
      if (value.empty()) throw std::invalid_argument("missing value for --" + key);
      add(cli_, key, value, "CLI");
    }
  }

  void read_parameter_options(const char* filename) {
    std::ifstream input(filename);
    if (!input) {
      if (check_only) return;
      throw std::runtime_error(std::string("cannot open parameter file ") + filename);
    }
    std::string line;
    int number = 0;
    while (std::getline(input, line)) {
      ++number;
      line = trim(line.substr(0, line.find('#')));
      const size_t group_end = line.find("::");
      if (group_end == std::string::npos || trim(line.substr(0, group_end)) != "ABE") continue;
      const std::string setting = trim(line.substr(group_end + 2));
      if (setting.compare(0, 3, "TP_") != 0) continue;
      const size_t equals = setting.find('=');
      if (equals == std::string::npos)
        throw std::invalid_argument("missing '=' in TP parameter at line " + std::to_string(number));
      const std::string name = trim(setting.substr(0, equals));
      std::string key;
      if (name == "TP_preconditioner") key = "preconditioner";
      else if (name == "TP_backend") key = "backend";
      else if (name == "TP_spectral_backend") key = "spectral-backend";
      else throw std::invalid_argument("unknown ABE::" + name);
      std::string value = trim(setting.substr(equals + 1));
      if (!value.empty() && value[0] == '"') {
        if (value.size() < 2 || value.back() != '"')
          throw std::invalid_argument("unterminated quoted TP parameter at line " + std::to_string(number));
        value = value.substr(1, value.size() - 2);
      }
      add(file_, key, value, "parfile");
    }
    if (input.bad()) throw std::runtime_error(std::string("cannot read parameter file ") + filename);
  }

  void resolve() {
    OptionValue selected = explicit_value("preconditioner", preconditioner_source);
#ifdef HAVE_MKL_PARDISO
    explicit_pardiso_ = selected.present && selected.value == "pardiso";
#endif
    if (selected.present) preconditioner = selected.value;
    else {
      const OptionValue legacy = environment("AMSS_TP_PRECONDITIONER");
      // Preserve the original precedence of AMSS_TP_PARDISO over the legacy
      // preconditioner variable, including validation of that variable.
      if (legacy.present && legacy.value != "mini" && legacy.value != "relax" && legacy.value != "hypre")
        throw std::invalid_argument("AMSS_TP_PRECONDITIONER must be mini, relax or hypre");
      const OptionValue pardiso = environment("AMSS_TP_PARDISO");
      if (pardiso.present && std::atoi(pardiso.value.c_str()) != 0) {
        preconditioner = "pardiso"; preconditioner_source = "environment";
      } else if (legacy.present) {
        preconditioner = legacy.value; preconditioner_source = "environment";
      } else preconditioner = capabilities.mini ? "mini" : "relax";
    }
    selected = explicit_value("backend", backend_source);
    explicit_backend_ = selected.present;
    if (!selected.present && preconditioner != "pardiso") {
      selected = environment(preconditioner == "mini" ? "AMSS_TP_AMG_BACKEND" :
                             preconditioner == "hypre" ? "AMSS_TP_HYPRE_BACKEND" : "AMSS_TP_RELAX_BACKEND");
      if (selected.present) backend_source = "environment";
    }
    backend = selected.present ? selected.value : preconditioner == "hypre" ? "cuda" : "cpu";
    validate("backend", backend);

    selected = explicit_value("spectral-backend", spectral_source);
    if (!selected.present) {
      selected = environment("AMSS_TP_SPECTRAL_BACKEND");
      if (selected.present) spectral_source = "environment";
    }
    spectral_backend = selected.present ? selected.value : "cpu";
    validate("spectral-backend", spectral_backend);

    if (preconditioner == "mini" && !capabilities.mini)
      throw std::invalid_argument("mini requested but AMSS_ENABLE_MINIHYPRE is disabled");
    if (preconditioner == "hypre" && !capabilities.hypre)
      throw std::invalid_argument("official HYPRE requested but AMSS_ENABLE_OFFICIAL_HYPRE is disabled");
    if (preconditioner == "hypre" && backend != "cuda")
      throw std::invalid_argument("this official HYPRE build supports only --backend cuda");
    if (preconditioner == "pardiso" && !capabilities.pardiso)
      throw std::invalid_argument("pardiso requested but HAVE_MKL_PARDISO is disabled");
    if (preconditioner == "pardiso" && backend != "cpu")
      throw std::invalid_argument("pardiso supports only --backend cpu");
    if (backend == "cuda" && preconditioner == "mini" && !capabilities.cuda_amg)
      throw std::invalid_argument("CUDA mini requested but AMSS_ENABLE_CUDA_AMG is disabled");
    if (backend == "cuda" && preconditioner == "relax" && !capabilities.cuda_relax)
      throw std::invalid_argument("CUDA relax requested but AMSS_ENABLE_CUDA_RELAX is disabled");
    if (spectral_backend == "cuda" && !capabilities.cuda_spectral)
      throw std::invalid_argument("CUDA spectral requested but AMSS_ENABLE_CUDA_SPECTRAL is disabled");
    const OptionValue transform = environment("AMSS_TP_CPU_TRANSFORM");
    if (transform.present) {
      if (transform.value != "direct" && transform.value != "fftw")
        throw std::invalid_argument("AMSS_TP_CPU_TRANSFORM must be direct or fftw");
      if (transform.value == "fftw" && (!capabilities.cpu_fftw || spectral_backend != "cpu"))
        throw std::invalid_argument("FFTW requires AMSS_ENABLE_CPU_FFTW and the CPU spectral backend");
    }
    const OptionValue cpu_jdv_cache = environment("AMSS_TP_CPU_JDV_CACHE");
    if(cpu_jdv_cache.present) {
      if(cpu_jdv_cache.value!="0" && cpu_jdv_cache.value!="1")
        throw std::invalid_argument("AMSS_TP_CPU_JDV_CACHE must be 0 or 1");
      if(cpu_jdv_cache.value=="1") {
        const OptionValue gpu_jdv=environment("AMSS_TP_GPU_JDV");
        if(!capabilities.cpu_jdv_cache || spectral_backend!="cpu" || (gpu_jdv.present && gpu_jdv.value=="1"))
          throw std::invalid_argument("CPU Jacobian cache requires AMSS_ENABLE_CPU_JDV_CACHE, CPU spectral and GPU_JDV=0");
      }
    }

    // The constructor historically validates this variable even when MiniAMG
    // is active. An explicit backend replaces both legacy backend variables;
    // otherwise preserve that existing no-argument behavior.
    if (!explicit_backend_ && preconditioner != "hypre"
#ifdef HAVE_MKL_PARDISO
        && !explicit_pardiso_
#endif
       ) {
      const OptionValue inactive = environment("AMSS_TP_RELAX_BACKEND");
      if (inactive.present) {
        validate("backend", inactive.value);
        if (inactive.value == "cuda" && !capabilities.cuda_relax)
          throw std::invalid_argument("CUDA relaxation requested but AMSS_ENABLE_CUDA_RELAX is disabled");
      }
    }
  }

  void install_environment() const {
    set_environment("AMSS_TP_PRECONDITIONER", preconditioner == "pardiso" ? "relax" : preconditioner);
    set_environment("AMSS_TP_PARDISO", preconditioner == "pardiso" ? "1" : "0");
    if (explicit_backend_) {
      set_environment("AMSS_TP_AMG_BACKEND", "cpu");
      set_environment("AMSS_TP_RELAX_BACKEND", "cpu");
    }
#ifdef HAVE_MKL_PARDISO
    // An explicit Pardiso selection promises a CPU preconditioner, including
    // its fallback. CUDA relaxation is not set up while Pardiso is active;
    // inheriting that flag would dereference an uninitialized fallback after
    // a factorization failure. Keep pure legacy environment behavior intact.
    if (explicit_pardiso_) set_environment("AMSS_TP_RELAX_BACKEND", "cpu");
#endif
    if (preconditioner == "mini") set_environment("AMSS_TP_AMG_BACKEND", backend);
    if (preconditioner == "hypre") {
      set_environment("AMSS_TP_HYPRE_BACKEND", backend);
      set_environment("AMSS_TP_AMG_BACKEND", "cpu");
      set_environment("AMSS_TP_RELAX_BACKEND", "cpu");
    }
    if (preconditioner == "relax") set_environment("AMSS_TP_RELAX_BACKEND", backend);
    set_environment("AMSS_TP_SPECTRAL_BACKEND", spectral_backend);
  }

  void print(std::ostream& output) const {
    output << "TP_OPTIONS preconditioner=" << preconditioner << " backend=" << backend
           << " spectral_backend=" << spectral_backend
           << " preconditioner_source=" << preconditioner_source
           << " backend_source=" << backend_source << " spectral_source=" << spectral_source
           << " capabilities_mini=" << capabilities.mini
           << " capabilities_cuda_amg=" << capabilities.cuda_amg
           << " capabilities_cuda_relax=" << capabilities.cuda_relax
           << " capabilities_cuda_spectral=" << capabilities.cuda_spectral
           << " capabilities_pardiso=" << capabilities.pardiso
           << " capabilities_hypre=" << capabilities.hypre
           << " capabilities_cpu_fftw=" << capabilities.cpu_fftw
           << " capabilities_cpu_jdv_cache=" << capabilities.cpu_jdv_cache
           << " check_only=" << check_only << '\n';
  }

  static void print_help(std::ostream& output) {
    output << "Usage: TwoPunctureABE [options]\n"
      "Solve initial data from TwoPunctureinput.par and write Ansorg.psid.\n"
      "  --preconditioner mini|relax|pardiso|hypre   Select the preconditioner.\n"
      "  --backend cpu|cuda                  Select its execution backend.\n"
      "  --spectral-backend cpu|cuda         Select spectral derivatives independently.\n"
      "  --check-options                    Print resolved choices/capabilities; do not solve.\n"
      "  --help, -h                         Show this help without reading input.\n"
      "Both --name value and --name=value are accepted. Pardiso requires MKL and CPU.\n"
      "Official hypre requires its separate MPI+CUDA build; it is not the handwritten mini shim.\n"
      "Parameter file keys: ABE::TP_preconditioner, ABE::TP_backend, ABE::TP_spectral_backend.\n"
      "Priority: command line > parameter file > AMSS_TP environment > compiled defaults.\n"
      "Defaults: mini when compiled in (otherwise relax); CPU preconditioner and spectral.\n"
      "An explicit backend replaces the active and clears the inactive legacy backend.\n"
      "--check-options reads TwoPunctureinput.par when present; it also works without it.\n";
  }
};

} // namespace amss_tp
#endif
