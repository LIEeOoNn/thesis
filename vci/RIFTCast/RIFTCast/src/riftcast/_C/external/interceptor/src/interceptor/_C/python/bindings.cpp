#include <pybind11/chrono.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <interceptor/client.h>
#include <interceptor/connection.h>
#include <interceptor/handler.h>
#include <interceptor/message.h>
#include <interceptor/payload.h>
#include <interceptor/server.h>
#include <interceptor/pybind11_json.hpp>

namespace py = pybind11;

namespace vci {
namespace interceptor {

void bindings(py::module_ &m) {
  py::enum_<MessageType>(m, "MessageType")
      .value("MessageTypeNotSet", MessageType::MessageTypeNotSet)
      .value("ProtocolMessage", MessageType::ProtocolMessage)
      .value("ErrorMessage", MessageType::ErrorMessage)
      .value("StandardMessage", MessageType::StandardMessage)
      .value("MonologueMessage", MessageType::MonologueMessage)
      .value("AcknowledeResponse", MessageType::AcknowledeResponse)
      .value("ErrorResponse", MessageType::ErrorResponse)
      .export_values();

  auto client_cls = py::class_<PyClient, std::shared_ptr<PyClient>>(m, "Client");
  auto connection_cls = py::class_<Connection, std::shared_ptr<Connection>>(m, "Connection");
  auto message_handler_cls =
      py::class_<MessageHandler, std::shared_ptr<MessageHandler>, PyMessageHandler>(m, "MessageHandler");
  auto message_promise_cls = py::class_<MessagePromise, std::shared_ptr<MessagePromise>>(m, "MessagePromise");
  auto message_cls = py::class_<Message, std::shared_ptr<Message>>(m, "Message");
  auto message_in_cls = py::class_<MessageIn, Message, std::shared_ptr<MessageIn>>(m, "MessageIn");
  auto message_out_cls = py::class_<MessageOut, Message, std::shared_ptr<MessageOut>>(m, "MessageOut");
  auto payload_cls = py::class_<Payload, std::shared_ptr<Payload>>(m, "Payload");
  auto server_cls = py::class_<PyServer, std::shared_ptr<PyServer>>(m, "Server");

  client_cls
      .def(py::init<const std::string &, int, py::object, int, int>(), py::arg("host"), py::arg("port"),
           py::arg("handler") = nullptr, py::arg("num_threads_net") = 2, py::arg("num_threads_handler") = 0)
      .def("run", &PyClient::py_run, py::arg("blocking") = true)
      .def("is_connected", &PyClient::is_connected)
      .def("wait_for_connection", &PyClient::wait_for_connection, py::arg("timeout_ms"))
      .def("run_one_pending_handler", &PyClient::run_one_pending_handler)
      .def("stop", &PyClient::py_stop, py::arg("run_pending_handlers") = false)
      .def("set_handler", &PyClient::py_set_handler)
      .def("async_send", &PyClient::async_send, py::arg("message"), py::arg("callback") = nullptr,
           py::arg("timeout_ms") = 0, py::arg("send_and_forget") = false,
           "Send the message asynchronously.\n"
           "\nArgs:\n"
           "  message: Message to be sent\n"
           "\nReturns:\n"
           "  Message promise to await response.\n"
           "\nRaises:\n"
           "  NotConnectedError: When no connection is active and the message cannot be sent\n");

  connection_cls.def("IsOpen", &Connection::IsOpen)
      .def("async_send", &Connection::async_send, py::arg("message"), py::arg("callback") = nullptr,
           py::arg("timeout_ms") = 0, py::arg("send_and_forget") = false)
      .def("Ping", &Connection::Ping);

  message_handler_cls.def(py::init<>())
      .def("OnConnect", &MessageHandler::OnConnect)
      .def("OnDisconnect", &MessageHandler::OnDisconnect)
      .def("OnMessage", &MessageHandler::OnMessage)
      .def("OnError", &MessageHandler::OnError);

  message_promise_cls.def("wait", &MessagePromise::wait)
      .def("wait_for", &MessagePromise::wait_for, py::arg("timeout_ms"));

  message_cls.def_property_readonly("id", &Message::id)
      .def_property_readonly("type", &Message::type)
      .def("is_error", &Message::is_error)
      .def_property_readonly("path", &Message::path)
      .def_property_readonly("error", &Message::error)
      .def_property_readonly("payload", &Message::payload);

  message_in_cls.def(py::init<>())
      .def("Acknowledge", &MessageIn::Acknowledge, py::arg("payload") = std::vector<std::shared_ptr<Payload>>())
      .def("ErrorResponse", &MessageIn::ErrorResponse, py::arg("error") = std::string("Error"),
           py::arg("payload") = std::vector<std::shared_ptr<Payload>>())
      .def("connection", [](MessageIn &self) { return self.connection().lock(); });

  message_out_cls
      .def(py::init<const std::string &, std::vector<std::shared_ptr<Payload>>>(), py::arg("path"),
           py::arg("payload") = std::vector<std::shared_ptr<Payload>>())
      .def(py::init<const std::string &, std::shared_ptr<Payload>>(), py::arg("path"), py::arg("payload"));

  payload_cls.def_static("WrapPyBytes", &Payload::WrapPyBytes, py::arg("data"))
      .def_static("FromPyObject", &Payload::FromPyObject)
      .def("PyMemoryView", &Payload::PyMemoryView)
      .def("ToPyObject", &Payload::ToPyObject)
      .def("Data", &Payload::Data)
      .def("Size", &Payload::Size);

  server_cls
      .def(py::init<int, py::object, int, int>(), py::arg("port"), py::arg("handler") = nullptr,
           py::arg("num_threads_net") = 2, py::arg("num_threads_handler") = 0)
      .def("run", &PyServer::py_run, py::arg("blocking") = true)
      .def("run_one_pending_handler", &PyServer::run_one_pending_handler)
      .def("stop", &PyServer::py_stop, py::arg("run_pending_handlers") = false)
      .def("set_handler", &PyServer::py_set_handler);

  m.def("path_handler", &path_handler, py::arg("path"),
        "Decorator to automatically register a Python method as a handler for a specific path.\n"
        "\nHandlers are not inherited by other classes.\n"
        "\nArgs:\n"
        "  path: The path for which the handler should be registered.\n"
        "\nReturns:\n"
        "  A function that registers the decorated method to be called instead of OnMessage for the "
        "given path.\n");
}

}  // namespace interceptor
}  // namespace vci
