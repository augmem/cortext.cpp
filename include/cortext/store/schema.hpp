#pragma once

#include "cortext/store/store.hpp"
#include <functional>
#include <string>

namespace cortext::store
{

/// @brief Brings the store's schema up to date for the requested @p embedding_dim.
///
/// An empty store gets the baseline schema (src/store/schema.cpp) with vec0
/// tables sized to `float[embedding_dim]` (default 512). Existing stores run
/// any unapplied migrations and must match @p embedding_dim on existing
/// `embeddings` and `current_memory_embeddings` vec0 tables (even when empty),
/// throwing std::runtime_error on dimension mismatch or unparseable vec0 DDL.
/// Throws std::invalid_argument if @p embedding_dim <= 0. Holds the SQLite
/// write lock (`BEGIN IMMEDIATE`) throughout.
///
/// @param store The store to migrate.
/// @param embedding_dim Vector dimension for vec0 tables (default 512).
void ApplyMigrations (Store &store, int embedding_dim = 512);

/// @brief Brings the store's schema up to date and runs @p post_migrate_hook
/// inside the same `BEGIN IMMEDIATE ... COMMIT` transaction.
///
/// If @p post_migrate_hook throws, all schema migrations and hook writes roll
/// back atomically.
void ApplyMigrationsWithPostHook (
    Store &store, int embedding_dim,
    const std::function<void (Store &)> &post_migrate_hook);

// --- Helpers for idempotent DDL (useful inside migrations) ---

/// @brief Checks if a table exists.
bool TableExists (Store &store, const std::string &table_name);

/// @brief Checks if a column exists in a table.
bool ColumnExists (Store &store, const std::string &table_name,
                   const std::string &column_name);

} // namespace cortext::store
