use std::ops::Deref;
// redis in background
// when queried for tensors, grabs a batch
// runs inference on a deployed model
// returns results to senders when inference completes
use std::sync::{Arc, Mutex};

use dashmap;
use flexbuffers;
use flexbuffers::FlexbufferSerializer;
use redis;
use redis::{aio, AsyncCommands, RedisError, RedisResult};
use redis::aio::MultiplexedConnection;
use serde::{Deserialize, Serialize};
use tokio;
use tokio::task::JoinHandle;
use uuid;

use crate::consts::*;
use crate::inference_primitives::*;

fn serialize<T>(value: T) -> FlexbufferSerializer where T: Serialize {
    let mut s = flexbuffers::FlexbufferSerializer::new();
    value.serialize(&mut s).unwrap();
    s
}

fn get_multiplexed_connection(rt_handle: &tokio::runtime::Handle, uri: &str) -> Result<aio::MultiplexedConnection, RedisError> {
    rt_handle.block_on(async {
        let client = redis::Client::open(uri)?;
        client.get_multiplexed_async_connection().await
    })
}

type PendingMap = Arc<dashmap::DashMap<u64, tokio::sync::oneshot::Sender<PositionInferenceResult>>>;

pub struct InferenceClient {
    pushing_connection: redis::aio::MultiplexedConnection,
    pulling_connection: redis::aio::MultiplexedConnection,
    pending: PendingMap,
    counter: std::sync::atomic::AtomicU64, // TODO(cmccarson) decide if should use
    client_id: uuid::Uuid,
    shutdown_tx: tokio::sync::watch::Sender<()>,
    inference_results_handle: Mutex<Option<JoinHandle<()>>>,
}

async fn listen_for_inference_results(mut pulling_connection: MultiplexedConnection, client_id: uuid::Uuid, pending: PendingMap, mut shutdown: tokio::sync::watch::Receiver<()>) {
    loop {
        tokio::select! {
                _ = shutdown.changed() => break,
                res = pulling_connection.brpop(client_id.to_string(), 0.0) => {
                    let (_key, payload): (String, Vec<u8>) = res.unwrap();
                    let r = flexbuffers::Reader::get_root(payload.as_slice()).unwrap();
                    let result = PositionInferenceResult::deserialize(r).unwrap();

                    let tx = pending.remove(&result.get_request_id()).unwrap().1;
                    let _ = tx.send(result);
                }
            }
    }
}

impl InferenceClient {
    pub fn new(uri: &str, rt_handle: tokio::runtime::Handle) -> Arc<Self> {
        let pushing_connection = get_multiplexed_connection(&rt_handle, uri).unwrap();
        let pulling_connection = get_multiplexed_connection(&rt_handle, uri).unwrap();
        let pulling_connection_for_closure = pulling_connection.clone();
        let pending = Arc::new(dashmap::DashMap::new());
        let pending_for_closure = pending.clone();
        let counter = std::sync::atomic::AtomicU64::new(0);
        let client_id = uuid::Uuid::new_v4();
        let client_id_for_closure = client_id.clone();
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(());
        let inference_results_handle = Mutex::new(Some(rt_handle.spawn(async move {
            listen_for_inference_results(pulling_connection_for_closure, client_id_for_closure, pending_for_closure, shutdown_rx).await
        })));

        let me = Self { pushing_connection, pulling_connection, pending, counter, client_id, shutdown_tx, inference_results_handle};
        let arc = Arc::new(me);
        arc
    }

    pub fn close(&self, rt: tokio::runtime::Handle) {
        self.shutdown_tx.send(()).expect(
            "Could not send shutdown signal to InferenceClient"
        );
        rt.block_on(async { self.inference_results_handle.lock().unwrap().take().unwrap().await.expect("Something went wrong while closing."); });
    }

    pub fn get_id(&self) -> uuid::Uuid {
        self.client_id
    }

    pub async fn send_tensor(&self, inf_req: PositionInferenceRequest) -> (u64, tokio::sync::oneshot::Receiver<PositionInferenceResult>) {
        let id = inf_req.get_id();
        let mut connection = self.pushing_connection.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let buf = serialize(inf_req);

        self.pending.insert(id, tx); // dashmap magic
        // insert tx, rx pair before going to redis

        let _: () = connection.rpush(INFERENCE_BUFFER_KEY, buf.view()).await.unwrap();

        (id, rx)
    }
    
    pub async fn single_inference(&self, inf_req: PositionInferenceRequest) -> PositionInferenceResult {
        let (_, rx) = self.send_tensor(inf_req).await;

        rx.await.unwrap()
    }
}

pub struct InferenceBatchManager {
    pulling_connection: redis::aio::MultiplexedConnection,
    pushing_connection: redis::aio::MultiplexedConnection,
    minimum_batch_size: usize,
    max_poll_misses: usize,
    short_poll_duration: f64,
    rt_handle: tokio::runtime::Handle,
}

impl InferenceBatchManager {
    // TODO handle disconnected clients; clean up their lists
    pub fn try_new(uri: &str, minimum_batch_size: usize, max_poll_misses: usize, short_poll_duration: f64, rt_handle: tokio::runtime::Handle) -> Result<Self, redis::RedisError> {
        let pulling_connection = match get_multiplexed_connection(&rt_handle, uri) {
            Ok(connection) => {
                connection
            }
            Err(what) => {
                return Err(what);
            }
        };

        let pushing_connection = match get_multiplexed_connection(&rt_handle, uri) {
            Ok(connection) => {
                connection
            }
            Err(what) => {
                return Err(what);
            }
        };

        Ok(Self { pulling_connection, pushing_connection, minimum_batch_size, max_poll_misses, short_poll_duration, rt_handle })
    }

    pub async fn get_batch(&mut self) -> (tch::Tensor, Vec<u64>, Vec<uuid::Uuid>) {
        let mut tens_buf: Vec<tch::Tensor> = Vec::new();
        let mut move_id_buf: Vec<u64> = Vec::new();
        let mut requester_id_buf: Vec<uuid::Uuid> = Vec::new();
        // TODO tokio run with timeout that returns whatever we got
        let mut count_misses = 0;
        while (tens_buf.len() < self.minimum_batch_size && count_misses < self.max_poll_misses) || (tens_buf.len() == 0) {
            let rr: redis::RedisResult<(String, Vec<u8>)> = self.pulling_connection.blpop(INFERENCE_BUFFER_KEY, self.short_poll_duration).await;
            match rr {
                Ok((_key, payload)) => {
                    let r = flexbuffers::Reader::get_root(payload.as_slice()).unwrap();
                    let (result, move_id, requester_id) = PositionInferenceRequest::deserialize(r).unwrap().into_tuple();
                    tens_buf.push(result.into_tensor());
                    move_id_buf.push(move_id);
                    requester_id_buf.push(requester_id);
                }
                Err(_) => {
                    if tens_buf.len() > 0 {
                        count_misses += 1;
                    }
                }
            }
        }
        (tch::Tensor::stack(&tens_buf, 0), move_id_buf, requester_id_buf)
    }

    pub fn python_get_batch(&mut self) -> (tch::Tensor, Vec<usize>, Vec<uuid::Uuid>) {
        todo!();
        // TODO marshall into tensor
        // self.rt.block_on(self.get_batch())
    }

    pub async fn publish_inference_results(&self, stacked_priors: tch::Tensor, value: Vec<f64>, move_ids: Vec<u64>, client_ids: Vec<uuid::Uuid>) {
        let mut connection = self.pushing_connection.clone();

        debug_assert_eq!(stacked_priors.size()[0] as usize, value.len());
        debug_assert_eq!(value.len(), move_ids.len());
        debug_assert_eq!(move_ids.len(), client_ids.len());
        let n = value.len();
        for i in 0..n {
            let result = PositionInferenceResult::new(PositionPrior::from_tensor(stacked_priors.get(i as i64)), value[i], move_ids[i]);
            let buf = serialize(result);
            let _: () = connection.rpush(client_ids[i].to_string(), buf.view()).await.unwrap(); // TODO could be bad
        }
    }
}
