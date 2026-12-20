#include "PortableStaging.hpp"

namespace PortableStaging {
// One TLS initializer across the runtime and its consumers, including MinGW.
thread_local std::map<std::string, Context> contexts;
thread_local Context *current = nullptr;
} // namespace PortableStaging
