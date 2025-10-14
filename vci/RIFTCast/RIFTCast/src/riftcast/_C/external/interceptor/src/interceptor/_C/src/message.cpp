#include <interceptor/message.h>

#include <iostream>

#include <interceptor/connection.h>

namespace vci {
namespace interceptor {

std::string MessageTypeToString(MessageType type) {
  switch (type) {
    case MessageTypeNotSet:
      return "MessageTypeNotSet";
    case ProtocolMessage:
      return "ProtocolMessage";
    case ErrorMessage:
      return "ErrorMessage";
    case StandardMessage:
      return "StandardMessage";
    case MonologueMessage:
      return "MonologueMessage";
    case AcknowledeResponse:
      return "AcknowledeResponse";
    case ErrorResponse:
      return "ErrorResponse";
    default:
      return "UnknownMessageType";
  }
}

MessagePromise::MessagePromise(MessageCallbackType callback)
    : callback_(std::move(callback)), promise_(), future_(promise_.get_future()) {}

MessagePromise::MessagePromise(MessagePromise&& other)
    : callback_(std::move(other.callback_)), promise_(std::move(other.promise_)), future_(std::move(other.future_)) {}

MessagePromise& MessagePromise::operator=(MessagePromise&& other) {
  if (this != &other) {
    callback_ = std::move(other.callback_);
    promise_ = std::move(other.promise_);
    future_ = std::move(other.future_);
  }
  return *this;
}

std::shared_ptr<MessageIn> MessagePromise::wait() {
  return wait_for(-1);
}

std::shared_ptr<MessageIn> MessagePromise::wait_for(int timeout_ms) {
  while (timeout_ms != 0) {
    int short_timeout_ms = 100;
    if (timeout_ms > 0 && timeout_ms < short_timeout_ms) {
      short_timeout_ms = timeout_ms;
    }
    if (future_.wait_for(std::chrono::milliseconds(short_timeout_ms)) == std::future_status::ready) {
      std::shared_ptr<MessageIn> message = future_.get();
      return message;
    }
    if (timeout_ms > 0) {
      timeout_ms -= short_timeout_ms;
    }
  }
  return nullptr;
}

void MessagePromise::done(std::shared_ptr<MessageIn> message) {
  promise_.set_value(message);
}

MessageCallbackType MessagePromise::get_callback() {
  return callback_;
}

Message::Message(int id, MessageType type, const std::string& path, const std::string& error,
                 std::vector<std::shared_ptr<Payload>> payload)
    : id_(id), type_(type), path_(path), error_(error), payload_(payload) {}

int Message::id() const {
  return id_;
}
MessageType Message::type() const {
  return type_;
}

bool Message::is_error() const {
  return (type_ == ErrorMessage || type_ == ErrorResponse);
}

bool Message::is_response() const {
  return (type_ == AcknowledeResponse || type_ == ErrorResponse);
}

const std::string& Message::path() const {
  return path_;
}

const std::string& Message::error() const {
  return error_;
}

const std::vector<std::shared_ptr<Payload>>& Message::payload() const {
  return payload_;
}

MessageOut::MessageOut(const std::string& path, std::shared_ptr<Payload> payload)
    : MessageOut(path, std::vector<std::shared_ptr<Payload>>({payload})) {}

MessageOut::MessageOut(const std::string& path, std::vector<std::shared_ptr<Payload>> payload)
    : Message(-1, MessageTypeNotSet, path, "", payload) {}

std::shared_ptr<SendBuffer> MessageOut::make_send_buffer(int id) {
  //////////////////////////////////////////////////////////////////////////////
  // Validate
  //////////////////////////////////////////////////////////////////////////////
  // Set Type depending on available callback
  if (type_ == MessageTypeNotSet || type_ == StandardMessage || type_ == MonologueMessage) {
    // if (callback_) {
    type_ = StandardMessage;
    // } else {
    //   type_ = MonologueMessage;
    // }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Bson encode header
  //////////////////////////////////////////////////////////////////////////////
  nlohmann::json data = {
      {"TYPE", type_},
      {"ID", id},
  };
  if (path_.size() > 0) {
    data["PATH"] = path_;
  }
  if (error_.size() > 0) {
    data["ERROR"] = error_;
  }
  if (payload_.size() > 0) {
    nlohmann::json payload_data = nlohmann::json::array();
    for (const auto& payload : payload_) {
      payload_data.push_back({
          {"SIZE", payload->Size()},
          {"TYPE", payload->Type()},
      });
      // ADD META
    }
    data["PAYLOAD"] = payload_data;
  }
  auto header = nlohmann::json::to_bson(data);

  //////////////////////////////////////////////////////////////////////////////
  // Build buffer list
  //////////////////////////////////////////////////////////////////////////////
  std::vector<boost::asio::const_buffer> buffer;
  buffer.reserve(1 + payload_.size());
  buffer.push_back(boost::asio::const_buffer(header.data(), header.size()));
  for (auto& payload : payload_) {
    buffer.push_back(boost::asio::const_buffer(payload->Data(), payload->Size()));
  }
  return std::make_shared<SendBuffer>(id, type_, payload_, std::move(header), std::move(buffer));
}

std::shared_ptr<MessageOut> MessageOut::MakeProtocolMessage(const std::string& path,
                                                            std::vector<std::shared_ptr<Payload>> payload) {
  auto message = std::make_shared<MessageOut>();
  message->type_ = ProtocolMessage;
  message->path_ = path, message->payload_ = payload;
  return message;
}

std::shared_ptr<MessageOut> MessageOut::MakeAcknowledgeResponse(int original_id, std::string original_path,
                                                                std::vector<std::shared_ptr<Payload>> payload) {
  auto message = std::make_shared<MessageOut>();
  message->id_ = original_id;
  message->type_ = AcknowledeResponse;
  message->path_ = original_path, message->payload_ = payload;
  return message;
}

std::shared_ptr<MessageOut> MessageOut::MakeErrorResponse(int original_id, std::string original_path, std::string error,
                                                          std::vector<std::shared_ptr<Payload>> payload) {
  auto message = std::make_shared<MessageOut>();
  message->id_ = original_id;
  message->type_ = ErrorResponse;
  message->path_ = original_path, message->error_ = error, message->payload_ = payload;
  return message;
}

MessageIn::MessageIn(std::weak_ptr<Connection> connection, std::shared_ptr<Buffer> buffer)
    : Message(), connection_(connection), buffer_(buffer) {
  const unsigned char* buffer_ptr = buffer_->Data();
  // Parse header
  int32_t header_size = *reinterpret_cast<const int32_t*>(buffer_ptr);
  nlohmann::json header;
  try {
    header = nlohmann::json::from_bson(buffer_->Data(), buffer_->Data() + header_size);
  } catch (nlohmann::json::parse_error& e) {
    throw InvalidMessage();
  }
  buffer_ptr += header_size;
  type_ = static_cast<MessageType>(header["TYPE"]);
  id_ = header["ID"];
  path_ = header.value("PATH", "");
  error_ = header.value("ERROR", "");
  // std::cout << "Got message:" << std::endl <<
  //   "- TYPE: " << MessageTypeToString(type_)  << std::endl <<
  //   "- ID: " << id_  << std::endl <<
  //   "- PATH: " << path_  << std::endl <<
  //   "- ERROR: " << error_  << std::endl;
  // Add payload
  if (header["PAYLOAD"].size() > 0) {
    // std::cout << "Payloads: (" << header["PAYLOAD"].size() << ")" << std::endl;
    for (nlohmann::json::iterator it = header["PAYLOAD"].begin(); it != header["PAYLOAD"].end(); ++it) {
      size_t payload_size = (*it)["SIZE"];
      payload_.push_back(Payload::WrapRawPtr(buffer_ptr, payload_size));
      buffer_ptr += payload_size;
      // std::cout << "  - Payload size: " << payload_size << std::endl;
      // std::cout << "  - Payload type: " << payload_type << std::endl;
    }
  }
}

MessageIn::~MessageIn() {
  buffer_->Release();
  // std::cout << "MessageIn Destructor (" << id_ << ")" << std::endl;
  if (type_ == StandardMessage && !has_responded_) {
    ErrorResponse("AUTO_ERROR_RESPONSE", {});
  }
}

void MessageIn::Acknowledge(std::vector<std::shared_ptr<Payload>> payload) {
  if (!has_responded_ && (type_ == StandardMessage || type_ == ProtocolMessage)) {
    if (std::shared_ptr<Connection> connection = connection_.lock()) {
      auto message = MessageOut::MakeAcknowledgeResponse(id_, path_, payload);
      connection->async_send_and_forget(std::move(message));
    }
    has_responded_ = true;
  }
}

void MessageIn::ErrorResponse(std::string error, std::vector<std::shared_ptr<Payload>> payload) {
  // std::cout << "MessageIn::ErrorResponse" << std::endl;
  if (!has_responded_ && type_ == StandardMessage) {
    if (std::shared_ptr<Connection> connection = connection_.lock()) {
      auto message = MessageOut::MakeErrorResponse(id_, path_, error, payload);
      connection->async_send_and_forget(std::move(message));
    }
    has_responded_ = true;
  }
}

std::weak_ptr<Connection> MessageIn::connection() const {
  return connection_;
}

}  // namespace interceptor
}  // namespace vci
