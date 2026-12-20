#include "CheckpointLoadTransaction.hpp"

namespace Mimir::Serialization {
// Keep the TLS initializer in one translation unit for MinGW as well as native builds.
thread_local std::vector<CheckpointLoadTransaction *>
    CheckpointLoadTransaction::active_transactions_;
} // namespace Mimir::Serialization
