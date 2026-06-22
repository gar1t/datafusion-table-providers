use std::any::Any;
use std::sync::Arc;

use crate::sql::arrow_sql_gen::sqlite::rows_to_arrow;
use crate::util::schema::SchemaValidator;
use crate::UnsupportedTypeAction;
use arrow::datatypes::{Field, Schema, SchemaRef};
use arrow_schema::DataType;
use async_trait::async_trait;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::memory::MemoryStream;
use datafusion::sql::TableReference;
use rusqlite::ToSql;
use snafu::prelude::*;
use tokio_rusqlite::Connection;

use super::AsyncDbConnection;
use super::DbConnection;
use super::Result;

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(display("ConnectionError {source}"))]
    ConnectionError {
        source: tokio_rusqlite::Error<rusqlite::Error>,
    },

    #[snafu(display("Unable to query: {source}"))]
    QueryError { source: rusqlite::Error },

    #[snafu(display("Failed to convert query result to Arrow: {source}"))]
    ConversionError {
        source: crate::sql::arrow_sql_gen::sqlite::Error,
    },
}

pub struct SqliteConnection {
    pub conn: Connection,
}

impl SchemaValidator for SqliteConnection {
    type Error = super::Error;

    fn is_data_type_supported(data_type: &DataType) -> bool {
        match data_type {
            DataType::Dictionary(_, _) | DataType::Interval(_) | DataType::Map(_, _) => false,
            DataType::List(inner_field)
            | DataType::FixedSizeList(inner_field, _)
            | DataType::LargeList(inner_field) => {
                match inner_field.data_type() {
                    dt if dt.is_primitive() => true,
                    DataType::Utf8
                    | DataType::Binary
                    | DataType::Utf8View
                    | DataType::BinaryView
                    | DataType::Boolean => true,
                    _ => false, // nested lists don't support anything else yet
                }
            }
            DataType::Struct(inner_fields) => inner_fields
                .iter()
                .all(|field| Self::is_data_type_supported(field.data_type())),
            _ => true,
        }
    }

    fn unsupported_type_error(data_type: &DataType, field_name: &str) -> Self::Error {
        super::Error::UnsupportedDataType {
            data_type: data_type.to_string(),
            field_name: field_name.to_string(),
        }
    }
}

impl DbConnection<Connection, &'static (dyn ToSql + Sync)> for SqliteConnection {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn as_async(&self) -> Option<&dyn AsyncDbConnection<Connection, &'static (dyn ToSql + Sync)>> {
        Some(self)
    }
}

#[async_trait]
impl AsyncDbConnection<Connection, &'static (dyn ToSql + Sync)> for SqliteConnection {
    fn new(conn: Connection) -> Self {
        SqliteConnection { conn }
    }

    async fn tables(&self, _schema: &str) -> Result<Vec<String>, super::Error> {
        let tables = self
            .conn
            .call(move |conn| {
                let mut stmt = conn.prepare(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
                )?;
                let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
                let tables: Result<Vec<_>, rusqlite::Error> = rows.collect();
                tables
            })
            .await
            .boxed()
            .context(super::UnableToGetTablesSnafu)?;

        Ok(tables)
    }

    async fn schemas(&self) -> Result<Vec<String>, super::Error> {
        Ok(vec!["main".to_string()])
    }

    async fn get_schema(
        &self,
        table_reference: &TableReference,
    ) -> Result<SchemaRef, super::Error> {
        let pragma_target = pragma_table_info_target(table_reference);
        let quoted = table_reference.to_quoted_string();
        let schema: SchemaRef = self
            .conn
            .call(move |conn| {
                // Prefer SQLite's declared column types over row sampling.
                // `SELECT * FROM t LIMIT 1` infers each column's Arrow
                // type from the first row's runtime cell type, so an
                // all-null cell yields `DataType::Null`, locking the
                // column at that type for the table's lifetime; later
                // queries that return real values then panic in the
                // arrow coalescer with `Null` vs `Utf8`. `PRAGMA
                // table_info` reads the declared types from the schema
                // and is unaffected by row content.
                if let Some(schema) = pragma_schema(conn, &pragma_target)? {
                    return Ok::<SchemaRef, rusqlite::Error>(schema);
                }
                // Fall back to row-sampling for anything PRAGMA can't
                // describe (e.g. some view/CTE shapes).
                let mut stmt = conn.prepare(&format!("SELECT * FROM {quoted} LIMIT 1"))?;
                let column_count = stmt.column_count();
                let rows = stmt.query([])?;
                let rec = rows_to_arrow(rows, column_count, None)
                    .context(ConversionSnafu)
                    .map_err(to_tokio_rusqlite_error)?;
                Ok(rec.schema())
            })
            .await
            .boxed()
            .context(super::UnableToGetSchemaSnafu)?;

        Self::handle_unsupported_schema(&schema, UnsupportedTypeAction::Error)
    }

    async fn query_arrow(
        &self,
        sql: &str,
        params: &[&'static (dyn ToSql + Sync)],
        projected_schema: Option<SchemaRef>,
    ) -> Result<SendableRecordBatchStream> {
        let sql = sql.to_string();
        let params = params.to_vec();

        let rec = self
            .conn
            .call(move |conn| {
                let mut stmt = conn.prepare(sql.as_str())?;
                for (i, param) in params.iter().enumerate() {
                    stmt.raw_bind_parameter(i + 1, param)?;
                }
                let column_count = stmt.column_count();
                let rows = stmt.raw_query();

                let rec = rows_to_arrow(rows, column_count, projected_schema)
                    .context(ConversionSnafu)
                    .map_err(to_tokio_rusqlite_error)?;
                Ok(rec)
            })
            .await
            .context(ConnectionSnafu)?;

        let schema = rec.schema();
        let recs = if rec.num_rows() > 0 {
            vec![rec]
        } else {
            vec![]
        };
        Ok(Box::pin(MemoryStream::try_new(recs, schema, None)?))
    }

    async fn execute(&self, sql: &str, params: &[&'static (dyn ToSql + Sync)]) -> Result<u64> {
        let sql = sql.to_string();
        let params = params.to_vec();

        let rows_modified = self
            .conn
            .call(move |conn| {
                let mut stmt = conn.prepare(sql.as_str())?;
                for (i, param) in params.iter().enumerate() {
                    stmt.raw_bind_parameter(i + 1, param)?;
                }
                let rows_modified = stmt.raw_execute()?;
                Ok(rows_modified)
            })
            .await
            .context(ConnectionSnafu)?;
        Ok(rows_modified as u64)
    }
}

fn to_tokio_rusqlite_error(e: impl Into<Error>) -> rusqlite::Error {
    rusqlite::Error::ToSqlConversionFailure(Box::new(e.into()))
}

/// Build the argument to `PRAGMA table_info(...)` for a table reference.
/// Includes the schema qualifier (`main`, `temp`, attached db) when one
/// is present so the PRAGMA looks up the same table SQL queries will hit.
fn pragma_table_info_target(table: &TableReference) -> String {
    let table_name = quote_ident(table.table());
    match table.schema() {
        Some(schema) => format!("{}.{}", quote_ident(schema), table_name),
        None => table_name,
    }
}

/// Quote an identifier for use inside the parenthesized PRAGMA argument.
/// SQLite accepts double-quoted identifiers; embedded `"` is escaped by
/// doubling.
fn quote_ident(name: &str) -> String {
    let escaped = name.replace('"', "\"\"");
    format!("\"{escaped}\"")
}

/// Read a table's column definitions via `PRAGMA table_info` and build
/// an Arrow schema from the declared SQLite types. Returns `Ok(None)`
/// when PRAGMA reports no columns (the reference is not a table or
/// view) so the caller can fall back to row sampling.
fn pragma_schema(conn: &rusqlite::Connection, target: &str) -> rusqlite::Result<Option<SchemaRef>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({target})"))?;
    let mut rows = stmt.query([])?;
    let mut fields: Vec<Field> = Vec::new();
    while let Some(row) = rows.next()? {
        let name: String = row.get("name")?;
        let decl_type: String = row.get("type")?;
        let notnull: i64 = row.get("notnull")?;
        let pk: i64 = row.get("pk")?;
        // SQLite treats an INTEGER PRIMARY KEY column as an alias for
        // ROWID; it is implicitly NOT NULL even when `notnull` is 0.
        let data_type = sqlite_affinity_to_arrow(&decl_type);
        let nullable = notnull == 0 && !(pk > 0 && matches!(data_type, DataType::Int64));
        fields.push(Field::new(&name, data_type, nullable));
    }
    if fields.is_empty() {
        Ok(None)
    } else {
        Ok(Some(Arc::new(Schema::new(fields))))
    }
}

/// Map a SQLite declared column type to its Arrow equivalent via
/// SQLite's [type affinity rules][rules]. An empty declared type
/// (untyped column) takes BLOB affinity per SQLite, but Utf8 is the
/// more useful default for downstream consumers.
///
/// [rules]: https://www.sqlite.org/datatype3.html#determination_of_column_affinity
fn sqlite_affinity_to_arrow(decl_type: &str) -> DataType {
    let t = decl_type.to_ascii_uppercase();
    if t.is_empty() {
        return DataType::Utf8;
    }
    if t.contains("INT") {
        return DataType::Int64;
    }
    if t.contains("CHAR") || t.contains("CLOB") || t.contains("TEXT") {
        return DataType::Utf8;
    }
    if t.contains("BLOB") {
        return DataType::Binary;
    }
    if t.contains("REAL") || t.contains("FLOA") || t.contains("DOUB") {
        return DataType::Float64;
    }
    // NUMERIC affinity. SQLite stores these as INTEGER or REAL
    // opportunistically; Float64 covers either without precision loss
    // beyond what NUMERIC already accepts.
    DataType::Float64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affinity_rules() {
        assert_eq!(sqlite_affinity_to_arrow("INTEGER"), DataType::Int64);
        assert_eq!(sqlite_affinity_to_arrow("BIGINT"), DataType::Int64);
        assert_eq!(sqlite_affinity_to_arrow("TEXT"), DataType::Utf8);
        assert_eq!(sqlite_affinity_to_arrow("VARCHAR(255)"), DataType::Utf8);
        assert_eq!(sqlite_affinity_to_arrow("CLOB"), DataType::Utf8);
        assert_eq!(sqlite_affinity_to_arrow("BLOB"), DataType::Binary);
        assert_eq!(sqlite_affinity_to_arrow("REAL"), DataType::Float64);
        assert_eq!(sqlite_affinity_to_arrow("DOUBLE"), DataType::Float64);
        assert_eq!(sqlite_affinity_to_arrow("FLOAT"), DataType::Float64);
        assert_eq!(sqlite_affinity_to_arrow("NUMERIC"), DataType::Float64);
        assert_eq!(sqlite_affinity_to_arrow(""), DataType::Utf8);
    }

    #[test]
    fn pragma_schema_reads_declared_types() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE note (
                id TEXT PRIMARY KEY,
                created INTEGER NOT NULL,
                value TEXT NOT NULL,
                metadata TEXT
            );",
        )
        .unwrap();
        let schema = pragma_schema(&conn, "\"note\"").unwrap().unwrap();
        assert_eq!(schema.fields().len(), 4);
        let f = |i: usize| schema.field(i);
        assert_eq!(f(0).name(), "id");
        assert_eq!(f(0).data_type(), &DataType::Utf8);
        assert_eq!(f(1).name(), "created");
        assert_eq!(f(1).data_type(), &DataType::Int64);
        assert!(!f(1).is_nullable());
        assert_eq!(f(2).name(), "value");
        assert_eq!(f(2).data_type(), &DataType::Utf8);
        assert!(!f(2).is_nullable());
        assert_eq!(f(3).name(), "metadata");
        assert_eq!(f(3).data_type(), &DataType::Utf8);
        assert!(f(3).is_nullable());
    }

    #[test]
    fn pragma_schema_unknown_table_returns_none() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        assert!(pragma_schema(&conn, "\"missing\"").unwrap().is_none());
    }
}
