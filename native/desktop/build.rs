use cxx_qt_build::{CxxQtBuilder, QmlModule};

fn main() {
    let builder = CxxQtBuilder::new_qml_module(
        QmlModule::new("GuiHTop")
            .qml_file("qml/Main.qml")
            .qml_file("qml/ManageHosts.qml")
            .qml_file("qml/DashboardCard.qml")
            .qml_file("qml/HistoryGraph.qml")
            .qml_file("qml/MetricBar.qml")
            .qml_file("qml/VramHolder.qml")
            .qml_file("qml/SingleDashboard.qml")
            .qml_file("qml/MultiDashboard.qml")
            .qml_file("qml/ProcessPanel.qml")
            .qml_file("qml/BarsCard.qml")
            .qml_file("qml/GaugeCard.qml")
            .qml_file("qml/CorvetteCard.qml")
            .qml_file("qml/LegacyCard.qml")
            .qml_file("qml/LegacyMulti.qml")
            .qml_file("qml/LegacyProcessTable.qml"),
    )
    .qrc("shared.qrc")
    .files(["src/main.rs"]);
    // qmlcachegen writes QML string literals such as "°C" into generated C++ as raw UTF-8.
    // MSVC reads source files in the ANSI code page unless told otherwise, so "°C" became "Â°C".
    // SAFETY: only adds a compiler flag to cxx-qt's cc::Build.
    let builder = unsafe {
        builder.cc_builder(|cc| {
            if cc.get_compiler().is_like_msvc() {
                cc.flag("/utf-8");
            }
        })
    };
    builder.build();
}
